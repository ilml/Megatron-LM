# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Online planner of replay trees.

For one tree the planner enumerates candidate plans ``(degree, primitive, (rounds, lanes))``,
places the response branches on the replay grid of every split candidate, estimates the time
of each candidate from a calibrated profile and returns the fastest one that fits in memory.
It follows the planner of AugTree (arXiv:2609.33133): the search is exhaustive over degree,
primitive and grid, and the placement of a candidate is a balanced makespan assignment.

With ``block_plans`` the search also scores, for every degree, a single-pass block plan
(:func:`~megatron.core.context_parallel.tree.block_placement.place_blocks`): the prompt is
held once, and every rank fetches the key-values it reads straight from their owners in one
exchange per layer. That is not one of AugTree's primitives. It pays where the latency of an
exchange, not the bytes it moves, bounds a ring.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Sequence

import numpy as np

from megatron.core.context_parallel.tree.block_placement import place_blocks
from megatron.core.context_parallel.tree.plan import BlockPlan, ReplayPlan, ReplayPrimitive
from megatron.core.ops.attention.tree_cp.layout import read_segments

BLOCK_PLAN_SCALE = "blocks"
"""Key of the calibration factor of single-pass block plans in ``ClusterProfile.scales``."""

Placement = tuple[tuple[tuple[int, ...], ...], ...]
"""Units of each lane of each round: ``placement[round][lane]``."""


@dataclass(frozen=True)
class AttentionShape:
    """Sizes of a model's attention tensors, which decide communication volume."""

    layers: int
    """Number of attention layers."""

    query_heads: int
    """Number of query heads."""

    kv_heads: int
    """Number of key-value heads."""

    head_dim: int
    """Channels per head."""

    value_bytes: int = 2
    """Bytes per tensor element; two for bfloat16."""

    @property
    def kv_token_bytes(self) -> int:
        """Bytes of the key and value of one token in one layer."""
        return 2 * self.kv_heads * self.head_dim * self.value_bytes

    @property
    def query_token_bytes(self) -> int:
        """Bytes of the query (or the attention output) of one token in one layer."""
        return self.query_heads * self.head_dim * self.value_bytes

    @property
    def log_sum_exp_token_bytes(self) -> int:
        """Bytes of the float32 log-sum-exp of one token in one layer."""
        return 4 * self.query_heads


@dataclass(frozen=True)
class ClusterProfile:
    """Calibrated costs of one model on one cluster.

    Times are seconds of a forward and backward through all layers on one rank. The defaults
    are placeholders with plausible ratios; measure a profile before trusting a plan.
    """

    token_seconds: float = 2.0e-5
    """Everything but attention kernels and communication, per token."""

    pair_seconds: float = 2.0e-9
    """Attention kernels, per pair of a query token and a key-value token it reads."""

    kv_byte_seconds: float = 1.0e-10
    """Key-value ring rotation, per byte a rank sends."""

    query_byte_seconds: float = 1.0e-10
    """Query ring rotation, per byte a rank sends."""

    reduction_byte_seconds: float = 1.0e-10
    """Partial-state reduction, per byte a rank sends."""

    exchange_seconds: float = 2.0e-4
    """Fixed cost of one point-to-point exchange."""

    call_seconds: float = 1.0e-4
    """Fixed cost of one block-kernel call."""

    pass_seconds: float = 5.0e-2
    """Fixed cost of one pass through the model."""

    token_bytes: float = 0.0
    """Device memory a rank holds per token between forward and backward."""

    memory_bytes: float = float("inf")
    """Device memory a rank may use for one tree."""

    scales: dict[str, float] = field(default_factory=dict)
    """Calibration factor of each primitive, keyed by ``ReplayPrimitive.value``, and of
    single-pass block plans, keyed by ``BLOCK_PLAN_SCALE``; default one."""

    def scale(self, primitive: ReplayPrimitive | str) -> float:
        """Calibration factor applied to the estimate of a plan with ``primitive``."""
        return self.scales.get(getattr(primitive, "value", primitive), 1.0)


@dataclass(frozen=True)
class PlanEstimate:
    """Predicted cost of a plan."""

    seconds: float
    """Predicted time of the tree."""

    prefill_seconds: float
    """Part spent in the prompt prefill; zero for a fused plan."""

    replay_seconds: float
    """Part spent in replay rounds, or in the single pass of a fused plan."""

    peak_bytes: float
    """Predicted peak device memory of the busiest rank."""


@dataclass(frozen=True)
class PlannedReplay:
    """The plan selected for a tree and what the search saw."""

    plan: ReplayPlan | BlockPlan
    """The selected plan; a block plan only from a planner with ``block_plans``."""

    estimate: PlanEstimate
    """Its predicted cost."""

    candidates: int
    """Number of feasible candidates that were scored."""


@lru_cache(maxsize=16)
def _subset_pairs(units: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All ``(subset, part)`` bitmask pairs with ``part`` inside ``subset``, grouped by subset.

    Returns the subsets, the parts and, for every subset in increasing order, the offset of
    its group. There are ``3 ** units`` pairs.
    """
    subsets = np.zeros(1, dtype=np.int64)
    parts = np.zeros(1, dtype=np.int64)
    for unit in range(units):
        bit = 1 << unit
        subsets = np.concatenate([subsets, subsets | bit, subsets | bit])
        parts = np.concatenate([parts, parts, parts | bit])
    order = np.lexsort((parts, subsets))
    subsets, parts = subsets[order], parts[order]
    offsets = np.searchsorted(subsets, np.arange(1 << units))
    return subsets, parts, offsets


def _exact_grid(weights: Sequence[float], rounds: int, lanes: int) -> Placement:
    """Optimal placement by dynamic programming over subsets of units."""
    units = len(weights)
    full = (1 << units) - 1
    subsets, parts, offsets = _subset_pairs(units)
    rest = subsets ^ parts
    load = np.zeros(1 << units)
    for unit, weight in enumerate(weights):
        load[1 << unit : 1 << (unit + 1)] = load[: 1 << unit] + weight
    load[0] = np.inf  # an empty lane is not allowed

    # split[j][S]: smallest makespan of the units S on j + 1 non-empty lanes.
    split = [load]
    for _ in range(lanes - 1):
        split.append(np.minimum.reduceat(np.maximum(split[-1][rest], load[parts]), offsets))
    # total[t][S]: smallest sum of round makespans of the units S in t + 1 rounds.
    total = [split[-1]]
    for _ in range(rounds - 1):
        total.append(np.minimum.reduceat(total[-1][rest] + split[-1][parts], offsets))

    def group(subset: int) -> slice:
        stop = offsets[subset + 1] if subset < full else len(subsets)
        return slice(offsets[subset], stop)

    def members(subset: int) -> tuple[int, ...]:
        return tuple(unit for unit in range(units) if subset >> unit & 1)

    placement = []
    remaining = full
    for level in range(rounds - 1, -1, -1):
        if level == 0:
            in_round = remaining
        else:
            pairs = group(remaining)
            best = np.argmin(total[level - 1][rest[pairs]] + split[-1][parts[pairs]])
            in_round = int(parts[pairs][best])
        remaining ^= in_round
        round_lanes = []
        for lane in range(lanes - 1, -1, -1):
            if lane == 0:
                in_lane = in_round
            else:
                pairs = group(in_round)
                best = np.argmin(np.maximum(split[lane - 1][rest[pairs]], load[parts[pairs]]))
                in_lane = int(parts[pairs][best])
            in_round ^= in_lane
            round_lanes.append(members(in_lane))
        placement.append(tuple(round_lanes))
    return tuple(placement)


def _greedy_grid(weights: Sequence[float], rounds: int, lanes: int) -> Placement:
    """Largest-first placement: seed every lane, then add where the objective grows least."""
    order = sorted(range(len(weights)), key=lambda unit: -weights[unit])
    cells: list[list[list[int]]] = [[[] for _ in range(lanes)] for _ in range(rounds)]
    loads = [[0.0] * lanes for _ in range(rounds)]
    # The largest units seed the lanes round by round, so units of similar size share a round.
    for index, unit in enumerate(order[: rounds * lanes]):
        cells[index // lanes][index % lanes].append(unit)
        loads[index // lanes][index % lanes] = weights[unit]
    for unit in order[rounds * lanes :]:
        best = min(
            ((round_index, lane) for round_index in range(rounds) for lane in range(lanes)),
            key=lambda cell: (
                max(loads[cell[0]][cell[1]] + weights[unit] - max(loads[cell[0]]), 0.0),
                loads[cell[0]][cell[1]],
            ),
        )
        cells[best[0]][best[1]].append(unit)
        loads[best[0]][best[1]] += weights[unit]
    return tuple(tuple(tuple(sorted(lane)) for lane in round_lanes) for round_lanes in cells)


def assign_grid(
    weights: Sequence[float], rounds: int, lanes: int, max_exact_units: int = 10
) -> Placement:
    """Place replay units on a grid of sequential rounds and concurrent lanes.

    Minimizes the sum over rounds of the largest lane load of the round, with every lane of
    every round holding at least one unit. The placement is optimal for up to
    ``max_exact_units`` units and a largest-first heuristic beyond.

    Args:
        weights: Work estimate of each unit.
        rounds: Number of rounds.
        lanes: Number of lanes per round.
        max_exact_units: Largest number of units solved exactly.

    Returns:
        The unit indices of each lane of each round.
    """
    if rounds * lanes > len(weights):
        raise ValueError("A replay grid needs at least one unit per lane and round.")
    if len(weights) <= max_exact_units:
        return _exact_grid(weights, rounds, lanes)
    return _greedy_grid(weights, rounds, lanes)


def grid_cost(weights: Sequence[float], placement: Placement) -> float:
    """Sum over rounds of the largest lane load: the objective of :func:`assign_grid`."""
    return sum(
        max(sum(weights[unit] for unit in lane) for lane in round_lanes)
        for round_lanes in placement
    )


class ReplayPlanner:
    """Selects the plan of each replay tree for one model and context-parallel group.

    Args:
        shape: Attention tensor sizes of the model.
        profile: Calibrated costs.
        group_size: Number of ranks in the context-parallel group.
        degrees: Candidate degrees; defaults to the powers of two up to ``group_size`` and
            ``group_size`` itself.
        primitives: Primitives the search may select.
        lanes: Lane counts the search may select; defaults to every divisor of the degree.
        max_rounds: Largest number of replay rounds.
        max_exact_units: Largest number of branches placed exactly.
        zigzag: Whether plans shard sequences over a lane in zigzag order.
        overlap_passes: Whether the engine keeps all passes of a tree alive at once (see
            :class:`TreeReplayEngine`): rounds then add up in memory instead of sharing it.
        fuse_passes: Whether the engine runs the prefill and a single replay round as one
            pass: such a plan then pays the fixed cost of a pass once.
        block_plans: Whether the search also scores a single-pass block plan with direct
            key-value exchange for every degree.
        block_tokens: Largest block of those plans, in tokens.
    """

    def __init__(
        self,
        shape: AttentionShape,
        profile: ClusterProfile,
        group_size: int,
        degrees: Sequence[int] | None = None,
        primitives: Sequence[ReplayPrimitive] = tuple(ReplayPrimitive),
        lanes: Sequence[int] | None = None,
        max_rounds: int = 4,
        max_exact_units: int = 10,
        zigzag: bool = True,
        overlap_passes: bool = False,
        fuse_passes: bool = False,
        block_plans: bool = False,
        block_tokens: int = 512,
    ) -> None:
        if degrees is None:
            degrees = sorted({2**power for power in range(group_size.bit_length())} | {group_size})
        self.shape = shape
        self.profile = profile
        self.degrees = tuple(degree for degree in degrees if 1 <= degree <= group_size)
        self.primitives = tuple(primitives)
        self.lanes = None if lanes is None else tuple(lanes)
        self.max_rounds = max_rounds
        self.max_exact_units = max_exact_units
        self.zigzag = zigzag
        self.overlap_passes = overlap_passes
        self.fuse_passes = fuse_passes
        self.block_plans = block_plans
        self.block_tokens = block_tokens

    def plan(self, prompt_length: int, response_lengths: Sequence[int]) -> PlannedReplay:
        """Return the fastest feasible plan of a tree.

        Args:
            prompt_length: Number of prompt tokens.
            response_lengths: Number of tokens of each response.

        Returns:
            The selected plan with its estimate.

        Raises:
            ValueError: If no candidate is feasible.
        """
        replay_lengths = [length - 1 for length in response_lengths]
        units = [branch for branch, length in enumerate(replay_lengths) if length > 0]
        grids: dict[tuple, Placement] = {}
        best: tuple[ReplayPlan | BlockPlan, PlanEstimate] | None = None
        candidates = 0
        for degree in self.degrees:
            for primitive, rounds, lanes in self._grids(degree, len(units)):
                placement: Placement = ()
                if rounds > 0:
                    weights = self._unit_weights(
                        primitive, degree // lanes, prompt_length, replay_lengths, units
                    )
                    key = (weights, rounds, lanes)
                    if key not in grids:
                        grids[key] = assign_grid(weights, rounds, lanes, self.max_exact_units)
                    placement = tuple(
                        tuple(tuple(units[unit] for unit in lane) for lane in round_lanes)
                        for round_lanes in grids[key]
                    )
                plan = ReplayPlan(degree, primitive, rounds, lanes, placement, self.zigzag)
                estimate = self.estimate(plan, prompt_length, replay_lengths)
                if estimate is None:
                    continue
                candidates += 1
                if best is None or estimate.seconds < best[1].seconds:
                    best = (plan, estimate)
        if self.block_plans:
            seen = set()
            for degree in self.degrees:
                blocks = place_blocks(
                    prompt_length,
                    replay_lengths,
                    degree,
                    block_tokens=self.block_tokens,
                    token_work=self.profile.token_seconds,
                    pair_work=self.profile.pair_seconds,
                )
                if blocks.ownership in seen:
                    continue
                seen.add(blocks.ownership)
                estimate = self.estimate_blocks(blocks)
                if estimate is None:
                    continue
                candidates += 1
                if best is None or estimate.seconds < best[1].seconds:
                    best = (blocks, estimate)
        if best is None:
            raise ValueError("No feasible plan: the tree fits no candidate in memory or in tokens.")
        return PlannedReplay(best[0], best[1], candidates)

    def estimate_blocks(self, plan: BlockPlan) -> PlanEstimate | None:
        """Predicted cost of a single-pass block plan, or ``None`` when it does not fit in memory.

        Every rank attends to its own rows while the rows it reads from other ranks travel:
        one exchange per layer forward, and two backward, which repeat the exchange and
        return the gradients of the received rows.

        Args:
            plan: A block plan that holds the prompt (``split`` is false).

        Returns:
            The estimate of the slowest rank, or ``None``.
        """
        if plan.split:
            raise ValueError("Only single-pass block plans are estimated.")
        shape, profile = self.shape, self.profile
        seconds = peak = 0.0
        for rank, own in enumerate(plan.ownership):
            tokens = sum(segment.length for segment in own)
            # A token at position p of its trajectory reads the p tokens before it and itself.
            pairs = sum(segment.length * (segment.start + segment.length / 2) for segment in own)
            received = 0
            calls = len(own)
            for peer, theirs in enumerate(plan.ownership):
                if peer == rank:
                    continue
                read = read_segments(own, theirs)
                received += sum(theirs[index].length for index in read)
                calls += len(read)
            exchange = 0.0
            if plan.degree > 1:
                exchange = shape.layers * (
                    3 * profile.exchange_seconds
                    + 3 * received * shape.kv_token_bytes * profile.kv_byte_seconds
                )
            seconds = max(seconds, self._pass_seconds(tokens, pairs, calls) + exchange)
            peak = max(
                peak, tokens * profile.token_bytes + 4 * (tokens + received) * shape.kv_token_bytes
            )
        if peak > profile.memory_bytes:
            return None
        seconds *= profile.scale(BLOCK_PLAN_SCALE)
        return PlanEstimate(seconds, 0.0, seconds, peak)

    def _grids(self, degree: int, units: int) -> list[tuple[ReplayPrimitive, int, int]]:
        """Candidate ``(primitive, rounds, lanes)`` of a degree."""
        grids = []
        if ReplayPrimitive.RING in self.primitives:
            grids.append((ReplayPrimitive.RING, 0, 1))
        for primitive in (ReplayPrimitive.TREE_MOVE_KV, ReplayPrimitive.MOVE_Q):
            if primitive not in self.primitives:
                continue
            for lanes in range(1, min(degree, units) + 1):
                if degree % lanes != 0 or (self.lanes is not None and lanes not in self.lanes):
                    continue
                for rounds in range(1, min(self.max_rounds, units // lanes) + 1):
                    grids.append((primitive, rounds, lanes))
        return grids

    def _unit_weights(
        self,
        primitive: ReplayPrimitive,
        lane_size: int,
        prompt_length: int,
        replay_lengths: Sequence[int],
        units: Sequence[int],
    ) -> tuple[float, ...]:
        """Work each branch adds to the lane that replays it.

        For TreeMoveKV that is its tokens, its attention tiles against the prompt and itself,
        and its share of the lane's key-value traffic. Under MoveQ the prompt tiles and the
        query traffic are spread over all ranks whatever the lane, so they are no lane work.
        """
        profile = self.profile
        weights = []
        for unit in units:
            length = replay_lengths[unit]
            weight = profile.token_seconds * length + profile.pair_seconds * length * length / 2
            if primitive is ReplayPrimitive.TREE_MOVE_KV:
                weight += profile.pair_seconds * length * prompt_length
                weight += self._ring_seconds(length, lane_size) * lane_size
            weights.append(weight)
        return tuple(weights)

    def _ring_seconds(self, tokens: float, ranks: int) -> float:
        """Communication of a key-value ring whose ranks each hold ``tokens / ranks`` rows."""
        if ranks == 1:
            return 0.0
        # Forward rotates the bundle ranks - 1 times; backward rotates bundle and gradient
        # ranks - 1 times and returns the gradient once.
        steps = ranks - 1
        sent = (3 * steps + 1) * tokens / ranks * self.shape.kv_token_bytes
        return self.shape.layers * (
            self.profile.kv_byte_seconds * sent + self.profile.exchange_seconds * (2 * steps + 1)
        )

    def _query_ring_seconds(self, tokens: float, ranks: int) -> float:
        """Communication of a MoveQ round with ``tokens`` replay tokens over ``ranks`` ranks."""
        if ranks == 1:
            return 0.0
        shape, profile = self.shape, self.profile
        steps = ranks - 1
        query, log_sum_exp = shape.query_token_bytes, shape.log_sum_exp_token_bytes
        # Forward moves queries and reduces (output, log-sum-exp); backward moves queries with
        # their state and output gradient and reduces query gradients.
        rotated = steps * tokens / ranks * (4 * query + log_sum_exp)
        reduced = steps * tokens / ranks * (2 * query + log_sum_exp)
        return shape.layers * (
            profile.query_byte_seconds * rotated
            + profile.reduction_byte_seconds * reduced
            + profile.exchange_seconds * (2 * steps + 2)
        )

    def _pass_seconds(self, tokens: float, pairs: float, calls: float) -> float:
        """Compute of one rank in one pass with ``calls`` forward kernel calls per layer."""
        profile = self.profile
        return (
            profile.pass_seconds
            + profile.token_seconds * tokens
            + profile.pair_seconds * pairs
            + profile.call_seconds * 2 * calls * self.shape.layers
        )

    def _sequence_calls(self, lengths: Sequence[int], lane_size: int) -> int:
        """Kernel calls one rank makes for the sequences of a lane against one bundle.

        Sequences of equal length are batched into one call per segment of the bundle. Zigzag
        sharding gives a rank two segments of a sequence, unless the lane is a single rank.
        """
        return (2 if self.zigzag and lane_size > 1 else 1) * len(set(lengths))

    def estimate(
        self, plan: ReplayPlan, prompt_length: int, replay_lengths: Sequence[int]
    ) -> PlanEstimate | None:
        """Predicted cost of a plan, or ``None`` when the plan is infeasible.

        A plan is infeasible when a rank would hold no token in a fused or replay pass or
        when the predicted peak memory exceeds the limit of the profile.

        Args:
            plan: The plan.
            prompt_length: Number of prompt tokens.
            replay_lengths: Number of replay tokens of each branch.

        Returns:
            The estimate, or ``None``.
        """
        shape, profile = self.shape, self.profile
        degree = plan.degree
        if plan.primitive is ReplayPrimitive.RING:
            lengths = [prompt_length + length for length in replay_lengths]
            if max(lengths) < degree:
                return None
            tokens = sum(lengths) / degree
            pairs = sum(length * length for length in lengths) / 2 / degree
            calls = (degree + 1) * self._sequence_calls(lengths, degree)
            seconds = self._pass_seconds(tokens, pairs, calls) + self._ring_seconds(
                sum(lengths), degree
            )
            peak = tokens * (profile.token_bytes + 4 * shape.kv_token_bytes)
            if peak > profile.memory_bytes:
                return None
            seconds *= profile.scale(plan.primitive)
            return PlanEstimate(seconds, 0.0, seconds, peak)

        lane_size = plan.lane_size
        # A prompt shorter than a prefill lane is prefilled by the first ranks of the lane.
        prefill_ranks = min(len(plan.prefill_lanes[0]), prompt_length)
        prompt_tokens = prompt_length / prefill_ranks
        prefill = self._pass_seconds(
            prompt_tokens,
            prompt_length * prompt_length / 2 / prefill_ranks,
            (prefill_ranks + 1) * self._sequence_calls([prompt_length], prefill_ranks),
        ) + self._ring_seconds(prompt_length, prefill_ranks)

        replay = 0.0
        round_tokens = 0.0  # tokens of a rank in the largest round
        alive_tokens = 0.0  # replay tokens whose activations a rank holds at once
        for round_lanes in plan.placement:
            total = sum(replay_lengths[branch] for lane in round_lanes for branch in lane)
            slowest = 0.0
            held = 0.0
            for lane in round_lanes:
                lengths = [replay_lengths[branch] for branch in lane]
                if max(lengths) < lane_size:
                    return None
                tokens = sum(lengths) / lane_size
                pairs = sum(length * length for length in lengths) / 2 / lane_size
                held = max(held, tokens)
                if plan.primitive is ReplayPrimitive.TREE_MOVE_KV:
                    pairs += sum(lengths) * prompt_length / lane_size
                    calls = lane_size + (lane_size + 1) * self._sequence_calls(lengths, lane_size)
                    seconds = self._pass_seconds(tokens, pairs, calls) + self._ring_seconds(
                        sum(lengths) + prompt_length, lane_size
                    )
                else:
                    pairs += total * prompt_length / degree
                    calls = degree + (lane_size + 1) * self._sequence_calls(lengths, lane_size)
                    seconds = self._pass_seconds(tokens, pairs, calls) + self._query_ring_seconds(
                        total, degree
                    )
                slowest = max(slowest, seconds)
            replay += slowest
            round_tokens = max(round_tokens, held)
            alive_tokens = alive_tokens + held if self.overlap_passes else round_tokens

        # Activations of the prefill stay alive during replay. A round is freed when it ends,
        # unless the passes overlap.
        cache = 2 * shape.layers * prompt_tokens * shape.kv_token_bytes
        buffers = 4 * (round_tokens + prompt_tokens) * shape.kv_token_bytes
        if plan.primitive is ReplayPrimitive.MOVE_Q:
            buffers = 8 * round_tokens * shape.query_token_bytes
        peak = (prompt_tokens + alive_tokens) * profile.token_bytes + cache + buffers
        if peak > profile.memory_bytes:
            return None
        scale = profile.scale(plan.primitive)
        total = prefill + replay
        if self.fuse_passes and len(plan.placement) == 1:
            # Prompt rows and replay rows go through the model in one call.
            total -= profile.pass_seconds
        return PlanEstimate(scale * total, scale * prefill, scale * replay, peak)


def flattened_ring_plan(
    degree: int, zigzag: bool = True, trajectories_per_pass: int = 0
) -> ReplayPlan:
    """Ring context parallelism over flattened prompt-response pairs, without prompt reuse.

    Args:
        degree: Number of ranks on the ring.
        zigzag: Whether sequences are sharded in zigzag order.
        trajectories_per_pass: Trajectories per forward-backward pass, like a micro-batch
            size; zero runs every trajectory in one pass.
    """
    return ReplayPlan(degree, ReplayPrimitive.RING, 0, 1, (), zigzag, trajectories_per_pass)


def prompt_reuse_ring_plan(
    degree: int, replay_lengths: Sequence[int], zigzag: bool = True
) -> ReplayPlan:
    """Prompt reuse with every branch on one ring of all ranks: no tree-aware placement."""
    branches = tuple(branch for branch, length in enumerate(replay_lengths) if length > 0)
    return ReplayPlan(degree, ReplayPrimitive.TREE_MOVE_KV, 1, 1, ((branches,),), zigzag)


def with_scales(
    profile: ClusterProfile, scales: dict[ReplayPrimitive | str, float]
) -> ClusterProfile:
    """Copy of a profile with calibration factors measured on held-out runs."""
    merged = dict(profile.scales)
    merged.update({getattr(key, "value", key): scale for key, scale in scales.items()})
    return replace(profile, scales=merged)
