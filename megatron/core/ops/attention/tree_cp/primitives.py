# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Distributed attention primitives over a tree context-parallel pass.

Each primitive is built once per pass and rank from the pass layout and then called by every
attention layer. ``forward`` returns the merged output and log-sum-exp of the local queries;
``backward`` returns the gradients of the local queries and key-values, including what other
ranks' queries contribute to the local key-values. All ranks of a pass call the same method
of the same primitive at the same time.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

import torch
from torch import Tensor

from megatron.core.ops.attention.tree_cp.backends import (
    BlockAttentionBackward,
    BlockAttentionForward,
)
from megatron.core.ops.attention.tree_cp.communication import (
    PendingExchange,
    PointToPoint,
    pack_tensors,
    packed_size,
    unpack_tensors,
)
from megatron.core.ops.attention.tree_cp.layout import (
    KernelCall,
    PassLayout,
    Segment,
    plan_kernel_calls,
    read_segments,
    segment_rows,
)
from megatron.core.ops.attention.tree_cp.reference import merge_partial_states


@dataclass
class AttentionTimers:
    """Wall-clock time one rank spent inside tree attention; filled only when timing is on."""

    forward_seconds: float = 0.0
    backward_seconds: float = 0.0
    kernel_calls: int = 0
    """Block-kernel calls, forward and backward; counted whether or not timing is on."""

    def reset(self) -> None:
        """Clear the timers and the call counter."""
        self.forward_seconds = 0.0
        self.backward_seconds = 0.0
        self.kernel_calls = 0


@dataclass
class BlockKernels:
    """The block kernels and softmax scale every primitive of a model shares."""

    forward: BlockAttentionForward
    backward: BlockAttentionBackward
    softmax_scale: float
    timers: AttentionTimers = field(default_factory=AttentionTimers)
    timed: bool = False

    def accumulate(
        self,
        calls: tuple[KernelCall, ...],
        query: Tensor,
        key: Tensor,
        value: Tensor,
        output: Tensor,
        log_sum_exp: Tensor,
        fresh: bool = False,
    ) -> None:
        """Evaluate ``calls`` and merge their partial states into ``output``/``log_sum_exp``.

        Args:
            calls: Calls planned together by ``plan_kernel_calls``.
            query: Packed queries.
            key: Packed keys of the bundle the calls read.
            value: Packed values of that bundle.
            output: Accumulated output of the queries, updated in place.
            log_sum_exp: Accumulated log-sum-exp of the queries, updated in place.
            fresh: Whether the accumulated state is still empty, so that the first call on
                a row can store its result without merging.
        """
        self.timers.kernel_calls += len(calls)
        for call in calls:
            partial, partial_lse = self.forward(
                call.query.take(query),
                call.key_value.take(key),
                call.key_value.take(value),
                call.causal,
                self.softmax_scale,
            )
            partial_lse = partial_lse.transpose(1, 2)
            if fresh and call.first:
                call.query.assign(output, partial.to(output.dtype))
                call.query.assign(log_sum_exp, partial_lse.to(log_sum_exp.dtype))
                continue
            merged, merged_lse = merge_partial_states(
                call.query.take(output), call.query.take(log_sum_exp), partial, partial_lse
            )
            call.query.assign(output, merged)
            call.query.assign(log_sum_exp, merged_lse)

    def backpropagate(
        self,
        calls: tuple[KernelCall, ...],
        grad_output: Tensor,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        output: Tensor,
        log_sum_exp: Tensor,
        grad_query: Tensor,
        grad_key: Tensor,
        grad_value: Tensor,
    ) -> None:
        """Add the gradients of ``calls`` to ``grad_query``, ``grad_key`` and ``grad_value``."""
        self.timers.kernel_calls += len(calls)
        for call in calls:
            block_grad_query, block_grad_key, block_grad_value = self.backward(
                call.query.take(grad_output),
                call.query.take(query),
                call.key_value.take(key),
                call.key_value.take(value),
                call.query.take(output),
                call.query.take(log_sum_exp).transpose(1, 2).contiguous(),
                call.causal,
                self.softmax_scale,
            )
            call.query.add(grad_query, block_grad_query)
            call.key_value.add(grad_key, block_grad_key)
            call.key_value.add(grad_value, block_grad_value)

    def now(self) -> float:
        """Current time, after waiting for queued device work when timing is on."""
        if not self.timed:
            return 0.0
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()


class TreeAttentionOperation(Protocol):
    """What an attention layer calls during a pass."""

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        prompt_key: Tensor | None,
        prompt_value: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Merged output ``[tokens, heads, dim]`` and log-sum-exp ``[tokens, heads]``."""
        ...

    def backward(
        self,
        grad_output: Tensor,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        prompt_key: Tensor | None,
        prompt_value: Tensor | None,
        output: Tensor,
        log_sum_exp: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor | None]:
        """Gradients of ``query``, ``key``, ``value``, ``prompt_key`` and ``prompt_value``."""
        ...


def _bundle(key: Tensor, value: Tensor, prompt_key: Tensor | None, prompt_value: Tensor | None):
    """Key-value bundle ``[2, tokens + prompt tokens, kv_heads, dim]`` of one rank."""
    if prompt_key is not None:
        key = torch.cat([key, prompt_key])
        value = torch.cat([value, prompt_value])
    return torch.stack([key, value])


def _split_bundle_grad(grad_bundle: Tensor, tokens: int, has_prompt: bool):
    """Gradients of the local and cached-prompt key-values from a bundle gradient."""
    grad_key, grad_value = grad_bundle[0], grad_bundle[1]
    if not has_prompt:
        return grad_key, grad_value, None, None
    return grad_key[:tokens], grad_value[:tokens], grad_key[tokens:], grad_value[tokens:]


def _empty_state(query: Tensor) -> tuple[Tensor, Tensor]:
    """The partial state over no key-values: zero output and a log-sum-exp of ``-inf``.

    States are accumulated in at least float32, whatever the precision of the queries.
    """
    dtype = torch.promote_types(query.dtype, torch.float32)
    output = torch.zeros(query.shape, dtype=dtype, device=query.device)
    log_sum_exp = torch.full(query.shape[:2], float("-inf"), dtype=dtype, device=query.device)
    return output, log_sum_exp


class MoveKVRing:
    """Queries stay; key-value bundles rotate around the rank's lane.

    This is ring context parallelism restricted to a lane. With one lane it is the ring a
    flattened sequence would use; with several lanes it is TreeMoveKV, where the key-values of
    sibling branches in other lanes never travel.

    Args:
        layout: Token ownership of the pass.
        rank: This rank's index in the group.
        kernels: Block kernels.
        link: Point-to-point channel on the group.
        device: Device of the row-index tensors.
    """

    def __init__(
        self,
        layout: PassLayout,
        rank: int,
        kernels: BlockKernels,
        link: PointToPoint,
        device: torch.device | None = None,
    ) -> None:
        lane = layout.lane_of(rank)
        position = lane.index(rank)
        self.kernels = kernels
        self.link = link
        self.next_rank = lane[(position + 1) % len(lane)]
        self.previous_rank = lane[(position - 1) % len(lane)]
        self.tokens = layout.token_count(rank)
        # The bundle this rank holds at each step: its own, then those of the ranks before it.
        origins = [lane[(position - step) % len(lane)] for step in range(len(lane))]
        self.bundle_rows = [layout.bundle_count(origin) for origin in origins]
        self.calls = [
            plan_kernel_calls(
                layout.tokens[rank],
                layout.tokens[origin],
                layout.prompt_count(origin),
                same_rank=origin == rank,
                same_lane=True,
                device=device,
            )
            for origin in origins
        ]

    def _rotate(self, bundle: Tensor, step: int) -> tuple[PendingExchange | None, Tensor | None]:
        """Start passing the bundle on and receiving the one of the next step, if any."""
        if step + 1 == len(self.calls):
            return None, None
        incoming = bundle.new_empty((2, self.bundle_rows[step + 1], *bundle.shape[2:]))
        pending = self.link.begin([(self.next_rank, bundle)], [(self.previous_rank, incoming)])
        return pending, incoming

    def forward(self, query, key, value, prompt_key, prompt_value):
        """See :class:`TreeAttentionOperation`."""
        start = self.kernels.now()
        output, log_sum_exp = _empty_state(query)
        bundle = _bundle(key, value, prompt_key, prompt_value)
        for step, calls in enumerate(self.calls):
            # The bundle travels on while this rank attends to it.
            pending, incoming = self._rotate(bundle, step)
            self.kernels.accumulate(
                calls, query, bundle[0], bundle[1], output, log_sum_exp, fresh=step == 0
            )
            self.link.end(pending)
            if incoming is not None:
                bundle = incoming
        output = output.to(query.dtype)
        self.kernels.timers.forward_seconds += self.kernels.now() - start
        return output, log_sum_exp

    def backward(
        self, grad_output, query, key, value, prompt_key, prompt_value, output, log_sum_exp
    ):
        """See :class:`TreeAttentionOperation`."""
        start = self.kernels.now()
        grad_query = torch.zeros_like(query)
        bundle = _bundle(key, value, prompt_key, prompt_value)
        grad_bundle = torch.zeros_like(bundle)
        steps = len(self.calls)
        for step, calls in enumerate(self.calls):
            self.kernels.backpropagate(
                calls,
                grad_output,
                query,
                bundle[0],
                bundle[1],
                output,
                log_sum_exp,
                grad_query,
                grad_bundle[0],
                grad_bundle[1],
            )
            if steps == 1:
                break
            # The bundle travels with its gradient. After the last step only the gradient is
            # still needed: it returns to the rank that owns the bundle.
            rows = self.bundle_rows[(step + 1) % steps]
            if step + 1 < steps:
                outgoing = torch.cat([bundle, grad_bundle])
                incoming = bundle.new_empty((4, rows, *bundle.shape[2:]))
                self.link.exchange([(self.next_rank, outgoing)], [(self.previous_rank, incoming)])
                bundle, grad_bundle = incoming[:2], incoming[2:]
            else:
                incoming = bundle.new_empty((2, rows, *bundle.shape[2:]))
                self.link.exchange(
                    [(self.next_rank, grad_bundle)], [(self.previous_rank, incoming)]
                )
                grad_bundle = incoming
        grads = _split_bundle_grad(grad_bundle, self.tokens, prompt_key is not None)
        self.kernels.timers.backward_seconds += self.kernels.now() - start
        return (grad_query, *grads)


class MoveQ:
    """Key-values stay; queries rotate around the group and partial states are reduced.

    Every rank evaluates the visiting queries against the key-values it owns and keeps the
    partial online-softmax states. One reduction then returns each state to the rank that owns
    the query, where the states merge into the exact output. The backward pass rotates the
    queries with their merged state and output gradient, and one reverse reduction returns the
    query gradients.

    Args:
        layout: Token ownership of the pass.
        rank: This rank's index in the group.
        kernels: Block kernels.
        link: Point-to-point channel on the group.
        device: Device of the row-index tensors.
    """

    def __init__(
        self,
        layout: PassLayout,
        rank: int,
        kernels: BlockKernels,
        link: PointToPoint,
        device: torch.device | None = None,
    ) -> None:
        ring = layout.ranks
        position = ring.index(rank)
        lane = layout.lane_of(rank)
        self.kernels = kernels
        self.link = link
        self.next_rank = ring[(position + 1) % len(ring)]
        self.previous_rank = ring[(position - 1) % len(ring)]
        self.tokens = layout.token_count(rank)
        self.home_calls = plan_kernel_calls(
            layout.tokens[rank],
            layout.tokens[rank],
            layout.prompt_count(rank),
            same_rank=True,
            same_lane=True,
            device=device,
        )
        self.visitors = [ring[(position - step) % len(ring)] for step in range(1, len(ring))]
        self.visitor_tokens = [layout.token_count(owner) for owner in self.visitors]
        self.visitor_calls = [
            plan_kernel_calls(
                layout.tokens[owner],
                layout.tokens[rank],
                layout.prompt_count(rank),
                same_rank=False,
                same_lane=owner in lane,
                device=device,
            )
            for owner in self.visitors
        ]
        # Ranks that evaluate this rank's queries and so return a partial state for them.
        self.hosts = [
            host
            for host in ring
            if host != rank
            and plan_kernel_calls(
                layout.tokens[rank],
                layout.tokens[host],
                layout.prompt_count(host),
                same_rank=False,
                same_lane=host in lane,
            )
        ]

    def _rotate(
        self, visiting: Tensor, step: int, row_shape: tuple[int, ...], dtype: torch.dtype
    ) -> tuple[PendingExchange | None, Tensor | None]:
        """Start passing a visiting message on and receiving the next one, if any.

        Args:
            visiting: Message this rank holds at ``step``; step zero is its own.
            step: Number of rotations done so far.
            row_shape: Shape of one token's part of a message.
            dtype: Element type of a message.

        Returns:
            The pending exchange and the buffer of the next message, ``[tokens, *row_shape]``.
        """
        if step == len(self.visitors):
            return None, None
        incoming = torch.empty(
            (self.visitor_tokens[step], *row_shape), dtype=dtype, device=visiting.device
        )
        pending = self.link.begin([(self.next_rank, visiting)], [(self.previous_rank, incoming)])
        return pending, incoming

    def forward(self, query, key, value, prompt_key, prompt_value):
        """See :class:`TreeAttentionOperation`."""
        start = self.kernels.now()
        output, log_sum_exp = _empty_state(query)
        bundle = _bundle(key, value, prompt_key, prompt_value)
        # Queries travel on while the rank that holds them attends for them.
        pending, incoming = self._rotate(query, 0, query.shape[1:], query.dtype)
        self.kernels.accumulate(
            self.home_calls, query, bundle[0], bundle[1], output, log_sum_exp, fresh=True
        )
        partial_states = []
        for step, (owner, calls) in enumerate(zip(self.visitors, self.visitor_calls), start=1):
            self.link.end(pending)
            visiting = incoming
            pending, incoming = self._rotate(visiting, step, query.shape[1:], query.dtype)
            if calls:
                partial, partial_lse = _empty_state(visiting)
                self.kernels.accumulate(
                    calls, visiting, bundle[0], bundle[1], partial, partial_lse, fresh=True
                )
                partial_states.append((owner, pack_tensors([partial_lse, partial.to(query.dtype)])))
        self.link.end(pending)
        specs = [(tuple(log_sum_exp.shape), log_sum_exp.dtype), (tuple(query.shape), query.dtype)]
        buffers = [
            (host, torch.empty(packed_size(specs), dtype=torch.uint8, device=query.device))
            for host in self.hosts
        ]
        self.link.exchange(partial_states, buffers, reduction=True)
        for _, buffer in buffers:
            partial_lse, partial = unpack_tensors(buffer, specs)
            output, log_sum_exp = merge_partial_states(output, log_sum_exp, partial, partial_lse)
        output = output.to(query.dtype)
        self.kernels.timers.forward_seconds += self.kernels.now() - start
        return output, log_sum_exp

    def backward(
        self, grad_output, query, key, value, prompt_key, prompt_value, output, log_sum_exp
    ):
        """See :class:`TreeAttentionOperation`."""
        start = self.kernels.now()
        grad_query = torch.zeros_like(query)
        bundle = _bundle(key, value, prompt_key, prompt_value)
        grad_bundle = torch.zeros_like(bundle)
        # A visiting message holds the log-sum-exp, queries, outputs and output gradients of
        # one rank; ``width`` is its number of bytes per token.
        head = (query.shape[1],)
        token_specs = [(head, log_sum_exp.dtype)] + [(tuple(query.shape[1:]), query.dtype)] * 3
        width = (packed_size(token_specs),)
        visiting = pack_tensors([log_sum_exp, query, output, grad_output]).view(-1, *width)
        pending, incoming = self._rotate(visiting, 0, width, torch.uint8)
        self.kernels.backpropagate(
            self.home_calls,
            grad_output,
            query,
            bundle[0],
            bundle[1],
            output,
            log_sum_exp,
            grad_query,
            grad_bundle[0],
            grad_bundle[1],
        )
        returned = []
        for step, (owner, tokens, calls) in enumerate(
            zip(self.visitors, self.visitor_tokens, self.visitor_calls), start=1
        ):
            self.link.end(pending)
            visiting = incoming
            pending, incoming = self._rotate(visiting, step, width, torch.uint8)
            rows = (tokens, *query.shape[1:])
            specs = [((tokens, query.shape[1]), log_sum_exp.dtype)] + [(rows, query.dtype)] * 3
            if calls:
                owner_lse, owner_query, owner_output, owner_grad = unpack_tensors(
                    visiting.reshape(-1), specs
                )
                owner_grad_query = torch.zeros_like(owner_query)
                self.kernels.backpropagate(
                    calls,
                    owner_grad,
                    owner_query,
                    bundle[0],
                    bundle[1],
                    owner_output,
                    owner_lse,
                    owner_grad_query,
                    grad_bundle[0],
                    grad_bundle[1],
                )
                returned.append((owner, owner_grad_query))
        self.link.end(pending)
        buffers = [(host, torch.empty_like(query)) for host in self.hosts]
        self.link.exchange(returned, buffers, reduction=True)
        for _, buffer in buffers:
            grad_query += buffer
        grads = _split_bundle_grad(grad_bundle, self.tokens, prompt_key is not None)
        self.kernels.timers.backward_seconds += self.kernels.now() - start
        return (grad_query, *grads)


class ExchangeKV:
    """Queries stay; every rank receives exactly the key-value rows its queries read.

    One exchange per layer moves each segment straight from its owner to the ranks that read
    it, whatever the placement of segments is. The backward pass repeats the exchange and
    then returns the gradients of the received rows to their owners. The prompt is either a
    sequence of the pass or, in a replay pass, cached: every rank then also receives the
    cached prompt rows of all other ranks.

    Args:
        layout: Token ownership of the pass.
        rank: This rank's index in the group.
        kernels: Block kernels.
        link: Point-to-point channel on the group.
        device: Device of the row-index tensors.
    """

    def __init__(
        self,
        layout: PassLayout,
        rank: int,
        kernels: BlockKernels,
        link: PointToPoint,
        device: torch.device | None = None,
    ) -> None:
        own = layout.tokens[rank]
        prompt = layout.prompt_count(rank)
        self.kernels = kernels
        self.link = link
        self.tokens = layout.token_count(rank)
        self.home_calls = plan_kernel_calls(
            own, own, prompt, same_rank=True, same_lane=True, device=device
        )
        # Per peer this rank reads from: the peer, the rows received and their kernel calls.
        self.sources: list[tuple[int, int, tuple[KernelCall, ...]]] = []
        # Per peer that reads from this rank: the peer and the local rows it receives.
        self.readers: list[tuple[int, slice | Tensor, int]] = []
        for peer in layout.lane_of(rank):
            if peer == rank:
                continue
            theirs = layout.tokens[peer]
            their_prompt = layout.prompt_count(peer)
            wanted = tuple(theirs[index] for index in read_segments(own, theirs))
            if wanted or their_prompt:
                calls = plan_kernel_calls(
                    own, wanted, their_prompt, same_rank=False, same_lane=True, device=device
                )
                rows = sum(segment.length for segment in wanted) + their_prompt
                self.sources.append((peer, rows, calls))
            read = read_segments(theirs, own)
            if read or prompt:
                rows = sum(own[index].length for index in read) + prompt
                self.readers.append((peer, self._lent_rows(own, read, prompt, device), rows))

    def _lent_rows(
        self,
        own: tuple[Segment, ...],
        read: tuple[int, ...],
        prompt: int,
        device: torch.device | None,
    ) -> slice | Tensor:
        """Rows of this rank's bundle a peer reads: the chosen segments, then the cached prompt."""
        if not prompt:
            return segment_rows(own, read, device)
        if not read:
            return slice(self.tokens, self.tokens + prompt)
        rows = segment_rows(own, read, device)
        if isinstance(rows, slice):
            rows = torch.arange(rows.start, rows.stop, device=device)
        return torch.cat([rows, torch.arange(self.tokens, self.tokens + prompt, device=device)])

    def _exchange(self, bundle: Tensor) -> tuple[PendingExchange | None, list[Tensor]]:
        """Start sending the rows other ranks read and receiving the rows this rank reads."""
        sends = [(peer, bundle[:, rows].contiguous()) for peer, rows, _ in self.readers]
        received = [bundle.new_empty((2, rows, *bundle.shape[2:])) for _, rows, _ in self.sources]
        pending = self.link.begin(
            sends, [(peer, buffer) for (peer, _, _), buffer in zip(self.sources, received)]
        )
        return pending, received

    def forward(self, query, key, value, prompt_key, prompt_value):
        """See :class:`TreeAttentionOperation`."""
        start = self.kernels.now()
        output, log_sum_exp = _empty_state(query)
        bundle = _bundle(key, value, prompt_key, prompt_value)
        # The rows travel while this rank attends to its own.
        pending, received = self._exchange(bundle)
        self.kernels.accumulate(
            self.home_calls, query, bundle[0], bundle[1], output, log_sum_exp, fresh=True
        )
        self.link.end(pending)
        for (_, _, calls), remote in zip(self.sources, received):
            self.kernels.accumulate(calls, query, remote[0], remote[1], output, log_sum_exp)
        output = output.to(query.dtype)
        self.kernels.timers.forward_seconds += self.kernels.now() - start
        return output, log_sum_exp

    def backward(
        self, grad_output, query, key, value, prompt_key, prompt_value, output, log_sum_exp
    ):
        """See :class:`TreeAttentionOperation`."""
        start = self.kernels.now()
        bundle = _bundle(key, value, prompt_key, prompt_value)
        pending, received = self._exchange(bundle)
        grad_query = torch.zeros_like(query)
        grad_bundle = torch.zeros_like(bundle)
        self.kernels.backpropagate(
            self.home_calls,
            grad_output,
            query,
            bundle[0],
            bundle[1],
            output,
            log_sum_exp,
            grad_query,
            grad_bundle[0],
            grad_bundle[1],
        )
        self.link.end(pending)
        returned = []
        for (peer, _, calls), remote in zip(self.sources, received):
            grad_remote = torch.zeros_like(remote)
            self.kernels.backpropagate(
                calls,
                grad_output,
                query,
                remote[0],
                remote[1],
                output,
                log_sum_exp,
                grad_query,
                grad_remote[0],
                grad_remote[1],
            )
            returned.append((peer, grad_remote))
        buffers = [
            (peer, bundle.new_empty((2, rows, *bundle.shape[2:]))) for peer, _, rows in self.readers
        ]
        self.link.exchange(returned, buffers)
        for (_, rows, _), (_, buffer) in zip(self.readers, buffers):
            grad_bundle[:, rows] += buffer
        grads = _split_bundle_grad(grad_bundle, self.tokens, prompt_key is not None)
        self.kernels.timers.backward_seconds += self.kernels.now() - start
        return (grad_query, *grads)
