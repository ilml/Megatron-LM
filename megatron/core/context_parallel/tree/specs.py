# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Layer specs whose self-attention core executes tree context-parallel passes."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

from megatron.core.ops.attention.tree_cp.modules import TreeContextParallelAttention
from megatron.core.transformer.spec_utils import ModuleSpec


def with_tree_attention(layer_spec: ModuleSpec, kernel_backend: str = "flash") -> ModuleSpec:
    """Return a transformer layer spec with tree context-parallel core attention.

    Args:
        layer_spec: Spec of a ``TransformerLayer`` with a ``SelfAttention`` sublayer, such as a
            GPT layer spec or the attention layer of a hybrid stack spec.
        kernel_backend: Block kernels the attention binds: ``"flash"`` or ``"torch"``.

    Returns:
        A copy of ``layer_spec``; only the core attention of its self-attention differs.
    """
    attention = layer_spec.submodules.self_attention
    core_attention = partial(TreeContextParallelAttention, kernel_backend=kernel_backend)
    return replace(
        layer_spec,
        submodules=replace(
            layer_spec.submodules,
            self_attention=replace(
                attention, submodules=replace(attention.submodules, core_attention=core_attention)
            ),
        ),
    )
