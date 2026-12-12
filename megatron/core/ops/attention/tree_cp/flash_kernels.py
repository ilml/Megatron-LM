# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Block attention kernels backed by FlashAttention's forward and backward entry points."""

from __future__ import annotations

import torch
from flash_attn.flash_attn_interface import _flash_attn_backward, _flash_attn_forward
from torch import Tensor


def flash_block_attention_forward(
    query: Tensor, key: Tensor, value: Tensor, causal: bool, softmax_scale: float
) -> tuple[Tensor, Tensor]:
    """See :func:`reference.torch_block_attention_forward` for the tensor contract."""
    output, log_sum_exp, _, _ = _flash_attn_forward(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        0.0,
        softmax_scale,
        causal=causal,
        window_size_left=-1,
        window_size_right=-1,
        softcap=0.0,
        alibi_slopes=None,
        return_softmax=False,
    )
    return output, log_sum_exp


def flash_block_attention_backward(
    grad_output: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    output: Tensor,
    log_sum_exp: Tensor,
    causal: bool,
    softmax_scale: float,
    deterministic: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """See :func:`reference.torch_block_attention_backward` for the tensor contract.

    ``deterministic`` selects FlashAttention's deterministic backward, which accumulates the
    key-value gradients in a fixed order.
    """
    grad_query = torch.empty_like(query)
    grad_key = torch.empty_like(key)
    grad_value = torch.empty_like(value)
    _flash_attn_backward(
        grad_output.contiguous(),
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        output.contiguous(),
        log_sum_exp.contiguous(),
        grad_query,
        grad_key,
        grad_value,
        0.0,
        softmax_scale,
        causal,
        -1,
        -1,
        0.0,
        None,
        deterministic,
    )
    return grad_query, grad_key, grad_value
