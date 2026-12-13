# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Plan-driven execution of a replay tree on one rank of a context-parallel group."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import Tensor

from megatron.core.context_parallel.tree.plan import (
    BlockPlan,
    ReplayPlan,
    ReplayPrimitive,
    block_layouts,
    fused_layouts,
    prefill_layout,
    replay_layouts,
)
from megatron.core.context_parallel.tree.tree import ReplayTree
from megatron.core.ops.attention.tree_cp.communication import CommunicationStats, PointToPoint
from megatron.core.ops.attention.tree_cp.layout import PROMPT_SEQUENCE, PassLayout
from megatron.core.ops.attention.tree_cp.modules import (
    PromptKeyValueCache,
    TreeAttentionState,
    TreeContextParallelAttention,
    TreePass,
)
from megatron.core.ops.attention.tree_cp.primitives import (
    ExchangeKV,
    MoveKVRing,
    MoveQ,
    TreeAttentionOperation,
)

PassKind = Literal["fused", "prefill", "replay"]


@dataclass
class PipelineNeighbors:
    """The ranks this rank exchanges activations with across pipeline stages."""

    group: torch.distributed.ProcessGroup
    """Pipeline group of this rank."""

    previous: int | None
    """Rank of the previous stage in ``group``; ``None`` on the first stage."""

    next: int | None
    """Rank of the next stage in ``group``; ``None`` on the last stage."""


@dataclass
class ReplayResult:
    """What one rank contributed to a replay tree."""

    loss: float = 0.0
    """Sum of the weighted token losses this rank computed, before scaling."""

    targets: int = 0
    """Number of predicted tokens this rank computed."""


@dataclass
class PhaseTimers:
    """Wall-clock time of one rank per kind of pass; filled only when timing is on."""

    fused_seconds: float = 0.0
    """Forward and backward of single-pass plans."""

    prefill_seconds: float = 0.0
    """Forward and backward of prompt prefill passes."""

    replay_seconds: float = 0.0
    """Forward and backward of response replay rounds."""

    def reset(self) -> None:
        """Clear all timers."""
        self.fused_seconds = self.prefill_seconds = self.replay_seconds = 0.0

    def add(self, kind: str, seconds: float) -> None:
        """Add time to the timer of a pass kind."""
        setattr(self, f"{kind}_seconds", getattr(self, f"{kind}_seconds") + seconds)


@dataclass
class _Pass:
    """One forward pass of this rank and what its backward needs."""

    kind: PassKind
    layout: PassLayout
    operation: TreeAttentionOperation | None
    read_cache: PromptKeyValueCache | None = None
    record_cache: PromptKeyValueCache | None = None
    received: Tensor | None = None
    output: Tensor | None = None
    loss: Tensor | None = None
    parts: tuple[_Pass, ...] = ()
    """The passes one model call runs together; ``operation`` and the caches are theirs."""

    def token_count(self, rank: int) -> int:
        """Rows of a rank in the pass."""
        if self.parts:
            return sum(part.layout.token_count(rank) for part in self.parts)
        return self.layout.token_count(rank)

    def tree_pass(self, rank: int) -> TreePass:
        """What the attention layers of a rank execute during the pass."""
        if not self.parts:
            return TreePass(self.operation, self.read_cache, self.record_cache)
        return TreePass(
            None, parts=tuple((part.token_count(rank), part.tree_pass(rank)) for part in self.parts)
        )


@dataclass
class _Targets:
    """Rows of a pass that predict a token, with the token and its loss weight."""

    rows: list[Tensor] = field(default_factory=list)
    labels: list[Tensor] = field(default_factory=list)
    weights: list[Tensor] = field(default_factory=list)

    def add(self, rows: Tensor, labels: Tensor, weight: float) -> None:
        """Add rows that predict ``labels`` with a common weight."""
        self.rows.append(rows)
        self.labels.append(labels)
        self.weights.append(torch.full((rows.numel(),), weight, dtype=torch.float64))


class TreeReplayEngine:
    """Runs replay trees through a model whose core attention is tree context-parallel.

    The ranks of ``group`` are replicas of the same model (or of the same pipeline stage). One
    tree is executed jointly by the first ``plan.degree`` of them: every rank embeds and
    processes only the tokens the plan gives it, and attention is the only operator that
    communicates. A split plan runs one prefill pass and then the replay rounds. Each round is
    backpropagated as soon as it has run, which frees its activations and leaves its gradient
    on the cached prompt key-values; the prefill pass is backpropagated last, seeded with the
    gradients all rounds accumulated. Gradients land on the model parameters of every rank;
    summing them over the group gives the gradient of the tree's loss.

    With ``overlap_passes`` the forward of every pass runs before any backward, and the
    backwards run in reverse order. A pipeline stage then starts the next pass while the
    following stage still works on the previous one, instead of idling until the previous
    pass has gone forward and backward through every stage. The activations of all passes of
    a tree are alive at the same time.

    With ``fuse_passes`` the prefill and the replay of a split plan with one round are one
    pass: a rank feeds its prompt rows and its replay rows to the model together, and every
    attention layer prefills the prompt rows and then replays the others against the prompt
    key-values of that layer. The tree then costs one traversal of the model, and of the
    pipeline stages, instead of two. Plans with several rounds keep their passes, which is
    what lets a round free its activations before the next one runs.

    :meth:`forward` instead builds every pass of a tree into one differentiable graph and
    leaves the backward, and the exchange between pipeline stages, to the caller. That is the
    form Megatron's forward-backward schedules need: a tree is one micro-batch (see
    ``megatron.core.context_parallel.tree.schedule``).

    Args:
        model: A ``GPTModel`` (or one pipeline stage of it) built with
            :class:`TreeContextParallelAttention` as core attention.
        group: Process group whose ranks execute trees together.
        pipeline: Neighbors across pipeline stages, or ``None`` without pipeline parallelism.
        timed: Whether to time attention and communication; adds device synchronization.
        overlap_passes: Whether to run all forwards of a tree before its backwards.
        fuse_passes: Whether to run the prefill and a single replay round as one pass.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        group: torch.distributed.ProcessGroup,
        pipeline: PipelineNeighbors | None = None,
        timed: bool = False,
        overlap_passes: bool = False,
        fuse_passes: bool = False,
    ) -> None:
        self.model = model
        self.group = group
        self.rank = torch.distributed.get_rank(group)
        self.group_size = torch.distributed.get_world_size(group)
        self.attention_layers = [
            module for module in model.modules() if isinstance(module, TreeContextParallelAttention)
        ]
        if not self.attention_layers:
            raise ValueError("The model has no tree context-parallel attention layers.")
        self.state = TreeAttentionState()
        for layer in self.attention_layers:
            layer.bind(self.state)
        self.kernels = self.attention_layers[0].kernels
        self.kernels.timed = timed
        self.communication = CommunicationStats()
        self.link = PointToPoint(group, self.communication, timed=timed)
        self.pipeline = pipeline
        self.pipeline_link = PointToPoint(pipeline.group) if pipeline is not None else None
        self.first_stage = getattr(model, "pre_process", True)
        self.last_stage = getattr(model, "post_process", True)
        if pipeline is not None and (
            self.first_stage != (pipeline.previous is None)
            or self.last_stage != (pipeline.next is None)
        ):
            raise ValueError("The pipeline neighbors do not match the stage of the model.")
        self.timed = timed
        self.overlap_passes = overlap_passes
        self.fuse_passes = fuse_passes
        self.phases = PhaseTimers()
        self._operations: dict[tuple[PassLayout, type], TreeAttentionOperation] = {}

    @property
    def device(self) -> torch.device:
        """Device of the model parameters."""
        return next(self.model.parameters()).device

    def run(
        self, tree: ReplayTree, plan: ReplayPlan | BlockPlan, loss_scale: float = 1.0
    ) -> ReplayResult:
        """Forward and backward one tree; accumulates parameter gradients.

        Args:
            tree: The replay tree. Every rank of the group passes the same tree.
            plan: The plan. Every rank of the group passes the same plan.
            loss_scale: Factor applied to the summed token losses before backpropagation.

        Returns:
            This rank's share of the unscaled loss and of the predicted tokens.
        """
        result = ReplayResult()
        if self.pipeline is None and not (self.first_stage and self.last_stage):
            raise ValueError("A pipeline stage needs its neighbors to run a tree by itself.")
        if self.rank >= plan.degree:
            return result
        passes = self._passes(tree, plan)
        if self.overlap_passes:
            for step in passes:
                self._timed(step, self._forward, step, tree, plan, loss_scale, result)
            # In reverse, the replay passes leave their gradients on the prompt key-values
            # before the prefill pass, which comes first, is backpropagated.
            for step in reversed(passes):
                self._timed(step, self._backward, step)
            return result
        first, *later = passes
        # A prefill pass stays open while the replay passes read its key-values and leave
        # gradients on them; its backward runs last. Any other pass is closed at once.
        prefill = first.record_cache is not None
        self._timed(first, self._forward, first, tree, plan, loss_scale, result)
        if not prefill:
            self._timed(first, self._backward, first)
        for step in later:
            self._timed(step, self._forward, step, tree, plan, loss_scale, result)
            self._timed(step, self._backward, step)
        if prefill:
            self._timed(first, self._backward, first)
        return result

    def forward(
        self,
        tree: ReplayTree,
        plan: ReplayPlan | BlockPlan,
        loss_scale: float = 1.0,
        received: Tensor | None = None,
    ) -> tuple[Tensor, ReplayResult]:
        """Forward every pass of one tree as a single differentiable graph.

        The replay passes read the prompt key-values of the prefill pass directly, so one
        backward on the returned tensor runs the replay passes before the prefill pass, in
        the same order on every rank. Nothing is exchanged with other pipeline stages: the
        caller passes the activations of the previous stage and sends the output on.

        Args:
            tree: The replay tree. Every rank of the group passes the same tree.
            plan: The plan. Every rank of the group passes the same plan.
            loss_scale: Factor applied to the summed token losses.
            received: On a later stage, the output of the previous stage for this rank.

        Returns:
            The output of the stage and this rank's share of the unscaled loss and of the
            predicted tokens. The output is the scaled loss on the last stage and otherwise
            the rows of all passes, ``[tokens, 1, hidden]``. A rank the plan leaves idle
            passes one row along that carries no gradient.
        """
        result = ReplayResult()
        if self.first_stage != (received is None):
            raise ValueError("Exactly the later stages receive activations.")
        if self.rank >= plan.degree:
            if received is None:
                parameter = next(self.model.parameters())
                received = torch.zeros(
                    (1, 1, self.model.config.hidden_size),
                    dtype=parameter.dtype,
                    device=parameter.device,
                    requires_grad=True,
                )
            return (received.sum() * 0.0 if self.last_stage else received * 1.0), result
        passes = self._passes(tree, plan, attached=True)
        first_row = 0
        for step in passes:
            rows = None
            if received is not None:
                rows = received[first_row : first_row + step.token_count(self.rank)]
                first_row += rows.shape[0]
            self._timed(step, self._forward, step, tree, plan, loss_scale, result, rows, False)
        if received is not None and first_row != received.shape[0]:
            raise ValueError("The previous stage sent a different number of rows.")
        if self.last_stage:
            output = passes[0].loss
            for step in passes[1:]:
                output = output + step.loss
        else:
            output = torch.cat([step.output for step in passes])
        return output, result

    def _timed(self, step: _Pass, function, *arguments) -> None:
        start = self.kernels.now()
        function(*arguments)
        self.phases.add(step.kind, self.kernels.now() - start)

    def _operation(self, layout: PassLayout, build: type) -> TreeAttentionOperation:
        key = (layout, build)
        if key not in self._operations:
            if len(self._operations) >= 64:
                self._operations.clear()
            self._operations[key] = build(layout, self.rank, self.kernels, self.link, self.device)
        return self._operations[key]

    def _passes(
        self, tree: ReplayTree, plan: ReplayPlan | BlockPlan, attached: bool = False
    ) -> list[_Pass]:
        """The passes of a tree this rank takes part in.

        A rank skips the prefill of a prompt that has fewer tokens than its prefill lane has
        ranks, when the prompt ends before the rank; it then replays without cached prompt
        key-values of its own. ``attached`` makes replay differentiate into the prefill.
        """
        passes: list[_Pass] = []

        def add(kind: PassKind, layout: PassLayout, build: type, **caches) -> None:
            if self.rank in layout.ranks:
                passes.append(_Pass(kind, layout, self._operation(layout, build), **caches))

        def fused() -> list[_Pass]:
            # One model call for the prefill and the replay round this rank takes part in.
            return [_Pass("fused", passes[0].layout, None, parts=tuple(passes))] if passes else []

        if isinstance(plan, BlockPlan):
            layouts = block_layouts(tree.prompt_length, plan, self.group_size)
            if not plan.split:
                add("fused", layouts[0], ExchangeKV)
                return passes
            cache = PromptKeyValueCache(attached or self.fuse_passes)
            add("prefill", layouts[0], MoveKVRing, record_cache=cache)
            add("replay", layouts[1], ExchangeKV, read_cache=cache)
            return fused() if self.fuse_passes else passes
        if plan.primitive is ReplayPrimitive.RING:
            for layout in fused_layouts(
                tree.prompt_length, tree.replay_lengths, plan, self.group_size
            ):
                add("fused", layout, MoveKVRing)
            return passes
        layouts = replay_layouts(tree.prompt_length, tree.replay_lengths, plan, self.group_size)
        fuse = self.fuse_passes and len(layouts) == 1
        cache = PromptKeyValueCache(attached or fuse)
        add(
            "prefill",
            prefill_layout(tree.prompt_length, plan, self.group_size),
            MoveKVRing,
            record_cache=cache,
        )
        build = MoveQ if plan.primitive is ReplayPrimitive.MOVE_Q else MoveKVRing
        for layout in layouts:
            add("replay", layout, build, read_cache=cache)
        return fused() if fuse else passes

    def _inputs(
        self, step: _Pass, tree: ReplayTree, plan: ReplayPlan | BlockPlan
    ) -> tuple[Tensor, Tensor, _Targets]:
        """Token ids, positions and prediction targets of this rank's rows in a pass."""
        if step.parts:
            ids, positions, targets = [], [], _Targets()
            first_row = 0
            for part in step.parts:
                part_ids, part_positions, part_targets = self._inputs(part, tree, plan)
                ids.append(part_ids)
                positions.append(part_positions)
                targets.rows += [rows + first_row for rows in part_targets.rows]
                targets.labels += part_targets.labels
                targets.weights += part_targets.weights
                first_row += part_ids.numel()
            return torch.cat(ids), torch.cat(positions), targets
        prompt_length = tree.prompt_length
        ids: list[Tensor] = []
        positions: list[Tensor] = []
        targets = _Targets()
        row = 0
        for segment in step.layout.tokens[self.rank]:
            positions.append(torch.arange(segment.start, segment.stop))
            if segment.sequence == PROMPT_SEQUENCE:
                ids.append(tree.prompt[segment.start : segment.stop])
                if segment.start < prompt_length <= segment.stop:
                    branches = self._first_token_branches(tree, plan)
                    last_row = row + prompt_length - 1 - segment.start
                    for branch in branches:
                        targets.add(
                            torch.tensor([last_row]),
                            tree.responses[branch][:1],
                            tree.weights[branch],
                        )
            else:
                # A trajectory is the prompt followed by the response without its last token.
                # Position p >= prompt_length - 1 predicts response token p - prompt_length + 1.
                response = tree.responses[segment.sequence]
                ids.append(tree.prompt[segment.start : min(segment.stop, prompt_length)])
                first = max(segment.start, prompt_length) - prompt_length
                ids.append(response[first : max(segment.stop - prompt_length, 0)])
                first_target = max(segment.start, prompt_length - 1)
                if first_target < segment.stop:
                    targets.add(
                        torch.arange(first_target, segment.stop) - segment.start + row,
                        response[
                            first_target - prompt_length + 1 : segment.stop - prompt_length + 1
                        ],
                        tree.weights[segment.sequence],
                    )
            row += segment.length
        return torch.cat(ids), torch.cat(positions), targets

    def _first_token_branches(self, tree: ReplayTree, plan: ReplayPlan | BlockPlan) -> list[int]:
        """Branches whose first response token this rank's prompt copy predicts."""
        if isinstance(plan, BlockPlan) or plan.primitive is not ReplayPrimitive.TREE_MOVE_KV:
            return list(range(len(tree.responses)))
        lane = self.rank // plan.lane_size
        branches = [branch for round_lanes in plan.placement for branch in round_lanes[lane]]
        if lane == 0:
            # Branches without replay tokens are placed nowhere; the first lane predicts them.
            branches += [branch for branch, length in enumerate(tree.replay_lengths) if length == 0]
        return branches

    def _forward(
        self,
        step: _Pass,
        tree: ReplayTree,
        plan: ReplayPlan | BlockPlan,
        loss_scale: float,
        result: ReplayResult,
        received: Tensor | None = None,
        exchange: bool = True,
    ) -> None:
        """Forward one pass. With ``exchange`` a later stage receives its input from the
        previous stage and a stage that is not the last sends its output on; without, the
        input is ``received`` and the output stays in ``step``."""
        ids, positions, targets = self._inputs(step, tree, plan)
        device = self.device
        last_position = int(positions.max())
        positions = positions.to(device)
        if self.first_stage:
            hidden = self.model.embedding(
                input_ids=ids.to(device).unsqueeze(0), position_ids=positions.unsqueeze(0)
            )
        else:
            if exchange:
                hidden = torch.empty(
                    (ids.numel(), 1, self.model.config.hidden_size),
                    dtype=next(self.model.parameters()).dtype,
                    device=device,
                )
                self.pipeline_link.exchange([], [(self.pipeline.previous, hidden)])
                hidden.requires_grad_(True)
                step.received = hidden
            else:
                hidden = received
            # A later stage reads its input from here rather than from the forward argument.
            self.model.set_input_tensor(hidden)
        rotary = getattr(self.model, "rotary_pos_emb", None)
        rotary_pos_emb = None
        if rotary is not None:
            rotary_pos_emb = rotary.get_emb(last_position + 1)[positions]
        self.state.current = step.tree_pass(self.rank)
        try:
            hidden = self.model.decoder(
                hidden_states=hidden, attention_mask=None, rotary_pos_emb=rotary_pos_emb
            )
        finally:
            self.state.current = None
            if not self.first_stage:
                self.model.set_input_tensor(None)
        step.output = hidden
        if not self.last_stage:
            if exchange:
                self.pipeline_link.exchange([(self.pipeline.next, hidden.detach())], [])
            return
        # Touch every row so the backward reaches the attention of ranks without targets.
        step.loss = hidden.sum() * 0.0
        if targets.rows:
            rows = torch.cat(targets.rows).to(device)
            labels = torch.cat(targets.labels).to(device)
            weights = torch.cat(targets.weights).to(device)
            output_weight = None
            if self.model.share_embeddings_and_output_weights:
                output_weight = self.model.shared_embedding_or_output_weight()
            logits, _ = self.model.output_layer(hidden[rows], weight=output_weight)
            logits = logits[:, 0].to(torch.promote_types(logits.dtype, torch.float32))
            token_losses = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
            weighted = (token_losses * weights.to(token_losses.dtype)).sum()
            step.loss = step.loss + weighted * loss_scale
            result.loss += float(weighted.detach())
            result.targets += rows.numel()

    def _backward(self, step: _Pass) -> None:
        tensors: list[Tensor] = []
        gradients: list[Tensor | None] = []
        if self.last_stage:
            tensors.append(step.loss)
            gradients.append(None)
        else:
            gradient = torch.empty_like(step.output)
            self.pipeline_link.exchange([], [(self.pipeline.next, gradient)])
            tensors.append(step.output)
            gradients.append(gradient)
        if step.record_cache is not None:
            seed_tensors, seed_gradients = step.record_cache.gradient_seeds()
            tensors += seed_tensors
            gradients += seed_gradients
        torch.autograd.backward(tensors, gradients)
        if not self.first_stage:
            self.pipeline_link.exchange([(self.pipeline.previous, step.received.grad)], [])
        step.output = step.loss = step.received = None
