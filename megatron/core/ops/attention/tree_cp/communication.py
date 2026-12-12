# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Point-to-point exchanges between the ranks of one context-parallel group."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor


@dataclass
class CommunicationStats:
    """Traffic one rank sent through a :class:`PointToPoint`."""

    bytes_sent: int = 0
    """Bytes sent in ring rotations and key-value exchanges."""

    reduction_bytes_sent: int = 0
    """Bytes sent in partial-state reductions and their reverse."""

    seconds: float = 0.0
    """Wall-clock time inside exchanges; only measured when timing is enabled."""

    reduction_seconds: float = 0.0
    """Part of ``seconds`` spent in reductions."""

    def reset(self) -> None:
        """Clear all counters."""
        self.bytes_sent = 0
        self.reduction_bytes_sent = 0
        self.seconds = 0.0
        self.reduction_seconds = 0.0


def pack_tensors(tensors: Sequence[Tensor]) -> Tensor:
    """Concatenate tensors of any dtypes into one byte buffer for a single message."""
    return torch.cat([tensor.contiguous().view(torch.uint8).reshape(-1) for tensor in tensors])


def packed_size(specs: Sequence[tuple[tuple[int, ...], torch.dtype]]) -> int:
    """Bytes ``pack_tensors`` produces for tensors of the given shapes and dtypes."""
    total = 0
    for shape, dtype in specs:
        count = 1
        for size in shape:
            count *= size
        total += count * torch.empty((), dtype=dtype).element_size()
    return total


def unpack_tensors(
    buffer: Tensor, specs: Sequence[tuple[tuple[int, ...], torch.dtype]]
) -> list[Tensor]:
    """Split a byte buffer written by ``pack_tensors`` back into typed tensors."""
    tensors = []
    offset = 0
    for shape, dtype in specs:
        size = packed_size([(shape, dtype)])
        chunk = buffer[offset : offset + size]
        if offset % torch.empty((), dtype=dtype).element_size() != 0:
            # A dtype view needs an aligned storage offset.
            chunk = chunk.clone()
        tensors.append(chunk.view(dtype).reshape(shape))
        offset += size
    return tensors


class PointToPoint:
    """Batched sends and receives on one process group, with traffic accounting.

    Args:
        group: Group whose ranks address each other.
        stats: Counters to update.
        timed: Whether to synchronize the device and time every exchange.
    """

    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        stats: CommunicationStats | None = None,
        timed: bool = False,
    ) -> None:
        self.group = group
        # torch addresses a peer by its global rank; callers address it by its rank in the group.
        self.global_ranks = torch.distributed.get_process_group_ranks(group)
        self.stats = stats if stats is not None else CommunicationStats()
        self.timed = timed

    def exchange(
        self,
        sends: Sequence[tuple[int, Tensor]],
        receives: Sequence[tuple[int, Tensor]],
        reduction: bool = False,
    ) -> None:
        """Send each tensor to its peer and fill each buffer from its peer, then wait.

        Every rank of the exchange must call this with matching operations. At most one
        message may travel between an ordered pair of ranks per call.

        Args:
            sends: ``(peer, tensor)`` pairs; ``peer`` is a rank of the group.
            receives: ``(peer, buffer)`` pairs; the buffer has the sender's shape and dtype.
            reduction: Whether to account the traffic as partial-state reduction.
        """
        peers = self.global_ranks
        operations = [
            torch.distributed.P2POp(torch.distributed.isend, tensor, peers[peer], self.group)
            for peer, tensor in sends
        ] + [
            torch.distributed.P2POp(torch.distributed.irecv, buffer, peers[peer], self.group)
            for peer, buffer in receives
        ]
        if not operations:
            return
        start = self._now() if self.timed else 0.0
        for request in torch.distributed.batch_isend_irecv(operations):
            request.wait()
        sent = sum(tensor.numel() * tensor.element_size() for _, tensor in sends)
        if reduction:
            self.stats.reduction_bytes_sent += sent
        else:
            self.stats.bytes_sent += sent
        if self.timed:
            elapsed = self._now() - start
            self.stats.seconds += elapsed
            if reduction:
                self.stats.reduction_seconds += elapsed

    @staticmethod
    def _now() -> float:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()
