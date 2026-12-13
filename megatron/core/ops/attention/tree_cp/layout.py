# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Token ownership of a tree context-parallel pass and the kernel calls it implies."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate

import torch
from torch import Tensor

PROMPT_SEQUENCE = -1
"""Sequence id of the shared prompt. Response branches use their index, from zero."""


@dataclass(frozen=True)
class Segment:
    """A run of consecutive tokens of one sequence held by one rank."""

    sequence: int
    """``PROMPT_SEQUENCE`` or the index of a response branch."""

    start: int
    """Position of the first token in the trajectory, counted from the first prompt token."""

    length: int
    """Number of tokens."""

    @property
    def stop(self) -> int:
        """Position after the last token."""
        return self.start + self.length


def split_evenly(length: int, parts: int) -> list[int]:
    """Sizes of ``parts`` consecutive chunks of ``length`` tokens that differ by at most one."""
    base, extra = divmod(length, parts)
    return [base + (1 if part < extra else 0) for part in range(parts)]


def shard_sequence(
    sequence: int, start: int, length: int, ranks: int, zigzag: bool
) -> list[tuple[Segment, ...]]:
    """Split one sequence over the ranks of a lane.

    Contiguous sharding gives rank ``r`` the ``r``-th of ``ranks`` chunks. Zigzag sharding cuts
    ``2 * ranks`` chunks and gives rank ``r`` chunks ``r`` and ``2 * ranks - 1 - r``, which
    balances causal attention work across the lane. Empty chunks are dropped. A lane of one
    rank keeps the sequence whole.

    Args:
        sequence: Sequence id of the tokens.
        start: Position of the first token.
        length: Number of tokens.
        ranks: Number of ranks in the lane.
        zigzag: Whether to pair early and late chunks.

    Returns:
        The segments of each rank, in the order the rank packs them.
    """
    zigzag = zigzag and ranks > 1
    chunks = 2 * ranks if zigzag else ranks
    sizes = split_evenly(length, chunks)
    starts = [start + offset for offset in accumulate(sizes, initial=0)]
    owned: list[tuple[Segment, ...]] = []
    for rank in range(ranks):
        chunk_ids = (rank, chunks - 1 - rank) if zigzag else (rank,)
        owned.append(
            tuple(
                Segment(sequence, starts[chunk], sizes[chunk])
                for chunk in chunk_ids
                if sizes[chunk] > 0
            )
        )
    return owned


@dataclass(frozen=True)
class PassLayout:
    """Token ownership of one pass over a context-parallel group.

    Every rank derives the same layout from the plan, so no ownership metadata is ever
    communicated.
    """

    tokens: tuple[tuple[Segment, ...], ...]
    """Segments each group rank processes in this pass, in packing order."""

    lanes: tuple[tuple[int, ...], ...]
    """Disjoint groups of ranks. A sequence of this pass lives on the ranks of one lane."""

    prompt: tuple[tuple[Segment, ...], ...] | None = None
    """Prompt segments whose cached key-values each rank holds; ``None`` outside replay."""

    def __post_init__(self) -> None:
        seen: set[int] = set()
        for lane in self.lanes:
            if seen.intersection(lane):
                raise ValueError("Lanes of a pass must be disjoint.")
            seen.update(lane)
        if self.prompt is not None and len(self.prompt) != len(self.tokens):
            raise ValueError("The prompt cache needs one entry per rank.")
        if any(not self.tokens[rank] for rank in seen):
            raise ValueError("Every rank of a pass needs at least one token.")

    def token_count(self, rank: int) -> int:
        """Number of tokens ``rank`` processes."""
        return sum(segment.length for segment in self.tokens[rank])

    def prompt_count(self, rank: int) -> int:
        """Number of cached prompt tokens ``rank`` holds."""
        if self.prompt is None:
            return 0
        return sum(segment.length for segment in self.prompt[rank])

    def bundle_count(self, rank: int) -> int:
        """Rows of the key-value bundle of ``rank``: its tokens, then its cached prompt."""
        return self.token_count(rank) + self.prompt_count(rank)

    def lane_of(self, rank: int) -> tuple[int, ...]:
        """The lane ``rank`` belongs to."""
        for lane in self.lanes:
            if rank in lane:
                return lane
        raise ValueError(f"Rank {rank} takes no part in this pass.")

    @property
    def ranks(self) -> tuple[int, ...]:
        """All participating ranks, lane after lane."""
        return tuple(rank for lane in self.lanes for rank in lane)


@dataclass(frozen=True)
class RowBlocks:
    """Rows of a packed tensor arranged as equally long blocks."""

    index: Tensor | None
    """``[blocks, length]`` row numbers, or ``None`` when the rows are consecutive."""

    first: int
    """First row when the rows are consecutive."""

    blocks: int
    """Number of blocks."""

    length: int
    """Rows per block."""

    def take(self, packed: Tensor) -> Tensor:
        """Gather ``[rows, ...]`` into ``[blocks, length, ...]``."""
        if self.index is None:
            rows = packed[self.first : self.first + self.blocks * self.length]
            return rows.reshape(self.blocks, self.length, *packed.shape[1:])
        return packed[self.index]

    def assign(self, packed: Tensor, blocks: Tensor) -> None:
        """Write ``[blocks, length, ...]`` back to the rows. Rows must be distinct."""
        if self.index is None:
            packed[self.first : self.first + self.blocks * self.length] = blocks.reshape(
                -1, *blocks.shape[2:]
            )
        else:
            packed[self.index] = blocks

    def add(self, packed: Tensor, blocks: Tensor) -> None:
        """Accumulate ``[blocks, length, ...]`` into the rows. Rows must be distinct."""
        if self.index is None:
            packed[self.first : self.first + self.blocks * self.length] += blocks.reshape(
                -1, *blocks.shape[2:]
            )
        else:
            packed[self.index] += blocks


_Runs = list[tuple[int, int]]
"""Rows of one block as ``(first row, row count)`` runs."""


def _row_blocks(blocks: list[_Runs], device: torch.device | None) -> RowBlocks:
    """Blocks from runs of rows, using the consecutive form when it applies."""
    length = sum(count for _, count in blocks[0])
    runs = [run for block in blocks for run in block]
    consecutive = all(
        first + count == next_first for (first, count), (next_first, _) in zip(runs, runs[1:])
    )
    if consecutive:
        return RowBlocks(None, runs[0][0], len(blocks), length)
    index = torch.stack(
        [
            torch.cat([torch.arange(first, first + count) for first, count in block])
            for block in blocks
        ]
    )
    return RowBlocks(index.to(device), 0, len(blocks), length)


def reads(query: Segment, key_value: Segment) -> bool:
    """Whether every token of ``key_value`` precedes ``query`` on the query's trajectory.

    The trajectory of a response token is the prompt followed by its own branch, so a segment
    reads earlier segments of its own sequence and, when the pass holds the prompt as its own
    sequence, the whole prompt.
    """
    return key_value.sequence in (query.sequence, PROMPT_SEQUENCE) and key_value.stop <= query.start


def read_segments(
    query_segments: tuple[Segment, ...], kv_segments: tuple[Segment, ...]
) -> tuple[int, ...]:
    """Indices of the key-value segments that at least one of the query segments reads."""
    return tuple(
        index
        for index, key_value in enumerate(kv_segments)
        if any(reads(query, key_value) for query in query_segments)
    )


def segment_rows(
    segments: tuple[Segment, ...], chosen: tuple[int, ...], device: torch.device | None = None
) -> slice | Tensor:
    """Rows of the chosen segments in the packed layout of ``segments``.

    Returns a slice when the rows are consecutive and a row-index tensor otherwise.
    """
    offsets = list(accumulate((segment.length for segment in segments), initial=0))
    blocks = _row_blocks([[(offsets[index], segments[index].length) for index in chosen]], device)
    if blocks.index is None:
        return slice(blocks.first, blocks.first + blocks.length)
    return blocks.index[0]


@dataclass(frozen=True)
class KernelCall:
    """One batched block-kernel evaluation."""

    query: RowBlocks
    """Rows of the query owner's packed tokens. No row appears in two blocks."""

    key_value: RowBlocks
    """Rows of the key-value owner's bundle. No row appears in two blocks."""

    causal: bool
    """Whether each query block reads its own key-values under the causal mask."""

    first: bool = False
    """Whether no earlier call of the same plan touches the query rows of this one."""


def plan_kernel_calls(
    query_segments: tuple[Segment, ...],
    kv_segments: tuple[Segment, ...],
    kv_prompt_tokens: int,
    same_rank: bool,
    same_lane: bool,
    device: torch.device | None = None,
) -> tuple[KernelCall, ...]:
    """Kernel calls for the queries of one rank against the key-value bundle of one rank.

    The bundle holds the rows of ``kv_segments`` followed by ``kv_prompt_tokens`` rows of
    cached prompt. Every query reads the cached prompt. A query segment reads the bundle
    segments that precede it on its trajectory (:func:`reads`) and, on its own rank, itself
    under the causal mask.

    Bundle segments read by the same set of query segments form one block pair: their rows
    against the rows of those query segments. Every visible pair of segments is therefore
    evaluated exactly once and no bundle row is used by two calls. Block pairs of equal shape
    whose query rows do not overlap are batched into one call.

    Args:
        query_segments: Segments of the query owner, in packing order.
        kv_segments: Segments of the key-value owner, in packing order.
        kv_prompt_tokens: Cached prompt rows at the end of the bundle.
        same_rank: Whether both sides are the same rank.
        same_lane: Whether both sides share a lane, so they may hold the same sequences.
        device: Device of the row-index tensors.

    Returns:
        The calls, the cached-prompt call first. ``first`` marks the calls whose query rows no
        earlier call of the result touches.
    """
    query_offsets = list(accumulate((segment.length for segment in query_segments), initial=0))
    kv_offsets = list(accumulate((segment.length for segment in kv_segments), initial=0))
    query_tokens, kv_tokens = query_offsets[-1], kv_offsets[-1]
    calls: list[KernelCall] = []
    touched: set[int] = set()

    def untouched(segments) -> bool:
        """Whether no earlier call covers these query segments; marks them as covered."""
        fresh = touched.isdisjoint(segments)
        touched.update(segments)
        return fresh

    if kv_prompt_tokens > 0 and query_tokens > 0:
        calls.append(
            KernelCall(
                RowBlocks(None, 0, 1, query_tokens),
                RowBlocks(None, kv_tokens, 1, kv_prompt_tokens),
                False,
                untouched(range(len(query_segments))),
            )
        )
    if not same_lane:
        return tuple(calls)

    # Bundle segments grouped by the query segments that read them.
    readers_of: dict[tuple[int, ...], _Runs] = {}
    for kv_offset, key_value in zip(kv_offsets, kv_segments):
        readers = tuple(
            index for index, query in enumerate(query_segments) if reads(query, key_value)
        )
        if readers:
            readers_of.setdefault(readers, []).append((kv_offset, key_value.length))

    # Batches of equally shaped block pairs: (query segments in use, query blocks, kv blocks).
    batches: dict[tuple[int, int], list[tuple[set[int], list[_Runs], list[_Runs]]]] = {}
    for readers, kv_rows in readers_of.items():
        query_rows: _Runs = [
            (query_offsets[index], query_segments[index].length) for index in readers
        ]
        shape = (sum(count for _, count in query_rows), sum(count for _, count in kv_rows))
        for batch in batches.setdefault(shape, []):
            if batch[0].isdisjoint(readers):
                break
        else:
            batch = (set(), [], [])
            batches[shape].append(batch)
        batch[0].update(readers)
        batch[1].append(query_rows)
        batch[2].append(kv_rows)
    for shape_batches in batches.values():
        for readers, query_blocks, kv_blocks in shape_batches:
            calls.append(
                KernelCall(
                    _row_blocks(query_blocks, device),
                    _row_blocks(kv_blocks, device),
                    False,
                    untouched(readers),
                )
            )

    if same_rank:
        causal: dict[int, tuple[list[int], list[_Runs]]] = {}
        for index, (query_offset, query) in enumerate(zip(query_offsets, query_segments)):
            members, query_blocks = causal.setdefault(query.length, ([], []))
            members.append(index)
            query_blocks.append([(query_offset, query.length)])
        for members, query_blocks in causal.values():
            blocks = _row_blocks(query_blocks, device)
            calls.append(KernelCall(blocks, blocks, True, untouched(members)))
    return tuple(calls)
