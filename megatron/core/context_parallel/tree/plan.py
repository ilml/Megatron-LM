# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Execution plans of a replay tree and the token ownership they imply."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from megatron.core.ops.attention.tree_cp.layout import (
    PROMPT_SEQUENCE,
    PassLayout,
    Segment,
    shard_sequence,
)


class ReplayPrimitive(Enum):
    """How the attention of a replay plan communicates."""

    RING = "ring"
    """No prompt reuse: every trajectory is a flat sequence on one key-value ring."""

    TREE_MOVE_KV = "tree_move_kv"
    """Prompt reuse; key-values rotate inside response-local lanes."""

    MOVE_Q = "move_q"
    """Prompt reuse; queries rotate to stationary key-values and partial states are reduced."""


@dataclass(frozen=True)
class ReplayPlan:
    """Plan ``(d, primitive, (b, s), X)`` of one replay tree.

    The first ``degree`` ranks of the context-parallel group execute the tree. A fused plan
    (``rounds == 0``) runs prompt and responses together, as flattened trajectories. A split
    plan prefills the prompt once and then replays the responses in ``rounds`` sequential
    rounds of ``lanes`` concurrent lanes; each lane is ``degree // lanes`` consecutive ranks.
    """

    degree: int
    """Number of ranks that execute the tree."""

    primitive: ReplayPrimitive
    """Communication primitive."""

    rounds: int
    """Replay rounds ``b``; zero for the fused plan."""

    lanes: int
    """Replay lanes per round ``s``; one for the fused plan."""

    placement: tuple[tuple[tuple[int, ...], ...], ...]
    """Branch indices replayed by each lane of each round: ``placement[round][lane]``."""

    zigzag: bool = True
    """Whether a sequence is sharded over its lane in zigzag order instead of contiguously."""

    trajectories_per_pass: int = 0
    """Fused plan only: trajectories per pass, like a micro-batch size; zero for one pass."""

    def __post_init__(self) -> None:
        if self.degree < 1 or self.lanes < 1 or self.degree % self.lanes != 0:
            raise ValueError("The number of lanes must divide the degree.")
        fused = self.primitive is ReplayPrimitive.RING
        if self.trajectories_per_pass < 0 or (self.trajectories_per_pass and not fused):
            raise ValueError("Only the fused ring plan splits trajectories into passes.")
        if fused != (self.rounds == 0):
            raise ValueError("Exactly the fused ring plan has zero replay rounds.")
        if fused and (self.lanes != 1 or self.placement):
            raise ValueError("The fused ring plan has one lane and no placement.")
        if len(self.placement) != self.rounds or any(
            len(round_lanes) != self.lanes for round_lanes in self.placement
        ):
            raise ValueError("The placement needs an entry per round and lane.")
        if any(not lane for round_lanes in self.placement for lane in round_lanes):
            raise ValueError("Every lane of every round must replay at least one branch.")

    @property
    def lane_size(self) -> int:
        """Ranks per replay lane."""
        return self.degree // self.lanes

    def lane_ranks(self, lane: int) -> tuple[int, ...]:
        """Ranks of a replay lane."""
        return tuple(range(lane * self.lane_size, (lane + 1) * self.lane_size))

    @property
    def prefill_lanes(self) -> tuple[tuple[int, ...], ...]:
        """Rank groups that each hold one copy of the prompt.

        TreeMoveKV keeps a copy per replay lane so that a lane's ring is self-contained;
        MoveQ keeps one copy sharded over all ranks. A prompt with fewer tokens than a group
        has ranks lives on the first ranks of the group (:func:`prefill_layout`).
        """
        if self.primitive is ReplayPrimitive.TREE_MOVE_KV:
            return tuple(self.lane_ranks(lane) for lane in range(self.lanes))
        return (tuple(range(self.degree)),)


@dataclass(frozen=True)
class BlockPlan:
    """Plan with free placement of token blocks, as in dynamic context parallelism.

    Any rank may own any segment; attention moves each segment's key-values straight to the
    ranks that read it (``ExchangeKV``). A single-pass plan holds the prompt once, as a
    sequence of its own, and every response branch follows it in the same pass. A split plan
    places the response blocks only: the prompt is prefilled on a zigzag ring over the ranks
    of the plan, as a prompt-reuse ring does (over its first ranks, when the prompt has fewer
    tokens than the plan has ranks), and the blocks are then replayed in one pass against the
    cached prompt key-values.
    """

    ownership: tuple[tuple[Segment, ...], ...]
    """Segments of each executing rank, in packing order. No rank is empty."""

    split: bool = False
    """Whether the prompt is prefilled in a pass of its own instead of being placed."""

    def __post_init__(self) -> None:
        if not self.ownership or any(not segments for segments in self.ownership):
            raise ValueError("A block plan needs at least one rank and no empty rank.")
        if self.split and any(
            segment.sequence == PROMPT_SEQUENCE
            for segments in self.ownership
            for segment in segments
        ):
            raise ValueError("A split block plan places response blocks only.")

    @property
    def degree(self) -> int:
        """Number of ranks that execute the tree."""
        return len(self.ownership)


class _Packing:
    """Segments of every rank: the first chunk of each sequence, then the second chunks.

    Zigzag sharding gives a rank two chunks of every sequence. Packed this way, equal chunks
    of sibling sequences are neighbours, so a batched kernel call reads consecutive rows.
    """

    def __init__(self, group_size: int) -> None:
        self.first: list[list[Segment]] = [[] for _ in range(group_size)]
        self.second: list[list[Segment]] = [[] for _ in range(group_size)]

    def add(self, ranks: tuple[int, ...], shards: list[tuple[Segment, ...]]) -> None:
        """Give each rank of a lane its shard of one sequence."""
        for rank, segments in zip(ranks, shards):
            self.first[rank].extend(segments[:1])
            self.second[rank].extend(segments[1:])

    def freeze(self) -> tuple[tuple[Segment, ...], ...]:
        """Segments of each rank in packing order."""
        return tuple(tuple(first + second) for first, second in zip(self.first, self.second))


def _check_lengths(lengths: tuple[int, ...], plan: ReplayPlan, branches: int) -> None:
    placed = sorted(
        branch for round_lanes in plan.placement for lane in round_lanes for branch in lane
    )
    expected = [branch for branch in range(branches) if lengths[branch] > 0]
    if placed != expected:
        raise ValueError("A split plan must place every branch with replay tokens exactly once.")


def fused_layouts(
    prompt_length: int, replay_lengths: tuple[int, ...], plan: ReplayPlan, group_size: int
) -> list[PassLayout]:
    """Ownership of the fused passes: each trajectory is one sequence on all ranks."""
    branches = len(replay_lengths)
    per_pass = plan.trajectories_per_pass or branches
    layouts = []
    ring = tuple(range(plan.degree))
    for first in range(0, branches, per_pass):
        packing = _Packing(group_size)
        for branch in range(first, min(first + per_pass, branches)):
            length = prompt_length + replay_lengths[branch]
            packing.add(ring, shard_sequence(branch, 0, length, plan.degree, plan.zigzag))
        layouts.append(PassLayout(packing.freeze(), (ring,)))
    return layouts


def prefill_layout(prompt_length: int, plan: ReplayPlan, group_size: int) -> PassLayout:
    """Ownership of the prefill pass: one prompt copy per prefill lane.

    Every rank of a pass holds a token, so a prompt with fewer tokens than a lane has ranks
    is prefilled by the first ranks of the lane, one token each. The other ranks of the lane
    take no part in the prefill and hold no cached prompt key-values during replay.
    """
    packing = _Packing(group_size)
    lanes = tuple(lane[:prompt_length] for lane in plan.prefill_lanes)
    for lane in lanes:
        packing.add(lane, shard_sequence(PROMPT_SEQUENCE, 0, prompt_length, len(lane), plan.zigzag))
    return PassLayout(packing.freeze(), lanes)


def replay_layouts(
    prompt_length: int, replay_lengths: tuple[int, ...], plan: ReplayPlan, group_size: int
) -> list[PassLayout]:
    """Ownership of each replay round: a lane holds its branches, sharded over its ranks."""
    _check_lengths(replay_lengths, plan, len(replay_lengths))
    prompt = prefill_layout(prompt_length, plan, group_size).tokens
    lanes = tuple(plan.lane_ranks(lane) for lane in range(plan.lanes))
    layouts = []
    for round_lanes in plan.placement:
        packing = _Packing(group_size)
        for lane, branches in zip(lanes, round_lanes):
            for branch in branches:
                packing.add(
                    lane,
                    shard_sequence(
                        branch, prompt_length, replay_lengths[branch], len(lane), plan.zigzag
                    ),
                )
        layouts.append(PassLayout(packing.freeze(), lanes, prompt))
    return layouts


def block_layouts(prompt_length: int, plan: BlockPlan, group_size: int) -> list[PassLayout]:
    """Ownership of the passes of a block plan: its single pass, or a prefill and a replay."""
    ring = tuple(range(plan.degree))
    ownership = plan.ownership + ((),) * (group_size - plan.degree)
    if not plan.split:
        return [PassLayout(ownership, (ring,))]
    packing = _Packing(group_size)
    # As in ``prefill_layout``: a short prompt is prefilled by the first ranks of the ring.
    prefill_ring = ring[:prompt_length]
    packing.add(
        prefill_ring, shard_sequence(PROMPT_SEQUENCE, 0, prompt_length, len(prefill_ring), True)
    )
    prefill = PassLayout(packing.freeze(), (prefill_ring,))
    return [prefill, PassLayout(ownership, (ring,), prefill.tokens)]
