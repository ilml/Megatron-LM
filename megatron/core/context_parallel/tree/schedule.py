# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Replay trees as micro-batches of Megatron's forward-backward schedules."""

from __future__ import annotations

from functools import partial
from typing import Iterator

import torch
from torch import Tensor

from megatron.core.context_parallel.tree.engine import ReplayResult, TreeReplayEngine


class TreeReplayForwardStep:
    """``forward_step_func`` that replays one tree per micro-batch.

    Pass an instance to a function of ``get_forward_backward_func``: without pipeline
    parallelism a micro-batch is forwarded and backpropagated at once, with it the trees go
    through the stages in the 1F1B order. The data iterator yields ``(tree, plan)`` or
    ``(tree, plan, loss_scale)``, the same items on every rank; the ranks of ``group`` that
    hold a replica of the model (or of one pipeline stage) execute each tree together.

    The loss of a micro-batch is ``loss_scale`` times the sum of the weighted token losses of
    its tree; ``loss_scale`` defaults to one over the number of predicted tokens. A rank
    backpropagates its share times the group size, so the mean over the group that
    ``DistributedDataParallel`` takes is the gradient of that loss; the schedule averages
    over the micro-batches. The reported ``"lm loss"`` is ``[loss sum, predicted tokens]`` of
    this rank.

    The model config needs ``variable_seq_lengths=True`` under pipeline parallelism: a stage
    sends the rows of all passes of a tree in one tensor whose size depends on the plan.

    Args:
        group: Process group whose ranks execute trees together.
        timed: Whether the engines time attention and communication.
        fuse_passes: Whether the engines run the prefill and a single replay round of a tree
            as one pass (see :class:`TreeReplayEngine`).
    """

    def __init__(
        self, group: torch.distributed.ProcessGroup, timed: bool = False, fuse_passes: bool = False
    ) -> None:
        self.group = group
        self.timed = timed
        self.fuse_passes = fuse_passes
        self._engines: dict[int, TreeReplayEngine] = {}

    def engine(self, model: torch.nn.Module) -> TreeReplayEngine:
        """The engine of a model chunk, created on first use."""
        while hasattr(model, "module"):
            model = model.module
        if id(model) not in self._engines:
            self._engines[id(model)] = TreeReplayEngine(
                model, self.group, timed=self.timed, fuse_passes=self.fuse_passes
            )
        return self._engines[id(model)]

    def __call__(self, data_iterator: Iterator, model: torch.nn.Module, *_):
        """Forward the next tree of the iterator; returns the stage output and the loss function."""
        tree, plan, *scale = next(data_iterator)
        loss_scale = scale[0] if scale else 1.0 / tree.target_count
        engine = self.engine(model)
        received = None if engine.first_stage else engine.model.decoder.input_tensor
        output, result = engine.forward(tree, plan, engine.group_size * loss_scale, received)
        return output, partial(_report, result=result)


def _report(output: Tensor, result: ReplayResult) -> tuple[Tensor, dict[str, Tensor]]:
    """The loss the schedule backpropagates and what this rank logs for the micro-batch."""
    logged = torch.tensor(
        [result.loss, float(result.targets)], dtype=torch.float64, device=output.device
    )
    return output, {"lm loss": logged}
