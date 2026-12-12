# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Selector for the block attention kernels of tree context-parallel attention."""

from __future__ import annotations

from functools import partial
from typing import Protocol

from torch import Tensor

from megatron.core.ops._backends import require


class BlockAttentionForward(Protocol):
    """Forward block kernel: output and log-sum-exp of query blocks over key-value blocks."""

    def __call__(
        self, query: Tensor, key: Tensor, value: Tensor, causal: bool, softmax_scale: float
    ) -> tuple[Tensor, Tensor]: ...


class BlockAttentionBackward(Protocol):
    """Backward block kernel: gradients of one block given the merged row state."""

    def __call__(
        self,
        grad_output: Tensor,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        output: Tensor,
        log_sum_exp: Tensor,
        causal: bool,
        softmax_scale: float,
    ) -> tuple[Tensor, Tensor, Tensor]: ...


def select_block_attention(
    backend: str = "flash", deterministic: bool = False
) -> tuple[BlockAttentionForward, BlockAttentionBackward]:
    """Return the forward and backward block kernels an operation will bind.

    Args:
        backend: ``"flash"`` for FlashAttention 2 or ``"torch"`` for the eager reference. A
            missing FlashAttention is reported here, at construction.
        deterministic: Whether the backward kernel must accumulate in a fixed order.
    """
    if backend == "torch":
        from megatron.core.ops.attention.tree_cp.reference import (
            torch_block_attention_backward,
            torch_block_attention_forward,
        )

        return torch_block_attention_forward, torch_block_attention_backward
    if backend != "flash":
        raise ValueError(f"Unknown block attention backend {backend!r}.")
    require(
        "flash_attn.flash_attn_interface",
        "_flash_attn_forward",
        "_flash_attn_backward",
        needed_by="Tree context-parallel attention with the flash backend",
    )
    from megatron.core.ops.attention.tree_cp.flash_kernels import (
        flash_block_attention_backward,
        flash_block_attention_forward,
    )

    return flash_block_attention_forward, partial(
        flash_block_attention_backward, deterministic=deterministic
    )
