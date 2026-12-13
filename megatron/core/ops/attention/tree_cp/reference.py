# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Eager PyTorch block attention with an explicit backward, and partial-state merging."""

from __future__ import annotations

import torch
from torch import Tensor

_ROW_TILE = 1024


def _working(x: Tensor) -> Tensor:
    """``x`` in the precision the kernels compute in: at least float32."""
    return x.to(torch.promote_types(x.dtype, torch.float32))


def _split_heads(x: Tensor, kv_heads: int) -> Tensor:
    """Working-precision ``[batch, kv_heads, group, tokens, dim]`` view of packed heads."""
    batch, tokens, heads, dim = x.shape
    return _working(x).permute(0, 2, 1, 3).reshape(batch, kv_heads, heads // kv_heads, tokens, dim)


def _merge_heads(x: Tensor) -> Tensor:
    """``[batch, kv_heads, group, tokens, dim]`` to ``[batch, tokens, heads, dim]``."""
    batch, kv_heads, group, tokens, dim = x.shape
    return x.reshape(batch, kv_heads * group, tokens, dim).permute(0, 2, 1, 3)


def _tile_scores(
    query_rows: Tensor, key: Tensor, first_row: int, causal: bool, softmax_scale: float
) -> Tensor:
    """Scaled scores of a run of query rows against every key, masked above the diagonal."""
    scores = torch.matmul(query_rows, key.transpose(-1, -2)) * softmax_scale
    if causal:
        rows = torch.arange(first_row, first_row + query_rows.shape[-2], device=scores.device)
        columns = torch.arange(key.shape[-2], device=scores.device)
        scores = scores.masked_fill(columns[None, :] > rows[:, None], float("-inf"))
    return scores


def torch_block_attention_forward(
    query: Tensor, key: Tensor, value: Tensor, causal: bool, softmax_scale: float
) -> tuple[Tensor, Tensor]:
    """Attention of query blocks over key-value blocks, with the log-sum-exp of the scores.

    Args:
        query: ``[batch, query_tokens, query_heads, dim]``.
        key: ``[batch, kv_tokens, kv_heads, dim]``.
        value: ``[batch, kv_tokens, kv_heads, dim]``.
        causal: Mask key ``j`` for query ``i`` when ``j > i``. Needs equal token counts.
        softmax_scale: Factor applied to the scores.

    Returns:
        The output ``[batch, query_tokens, query_heads, dim]`` in the query's dtype and the
        log-sum-exp ``[batch, query_heads, query_tokens]`` in at least float32.
    """
    if causal and query.shape[1] != key.shape[1]:
        raise ValueError("A causal block needs as many key-value tokens as query tokens.")
    kv_heads = key.shape[2]
    query_h = _split_heads(query, kv_heads)
    key_h = _split_heads(key, kv_heads)
    value_h = _split_heads(value, kv_heads)
    output = torch.empty_like(query_h)
    log_sum_exp = query_h.new_empty(query_h.shape[:-1])
    for first_row in range(0, query_h.shape[-2], _ROW_TILE):
        rows = slice(first_row, first_row + _ROW_TILE)
        scores = _tile_scores(query_h[..., rows, :], key_h, first_row, causal, softmax_scale)
        tile_lse = torch.logsumexp(scores, dim=-1)
        probabilities = torch.exp(scores - tile_lse.unsqueeze(-1))
        output[..., rows, :] = torch.matmul(probabilities, value_h)
        log_sum_exp[..., rows] = tile_lse
    batch, tokens, heads, _ = query.shape
    return (
        _merge_heads(output).to(query.dtype).contiguous(),
        log_sum_exp.reshape(batch, heads, tokens),
    )


def torch_block_attention_backward(
    grad_output: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    output: Tensor,
    log_sum_exp: Tensor,
    causal: bool,
    softmax_scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Gradients of one block given the merged output and log-sum-exp of its queries.

    ``output`` and ``log_sum_exp`` are those of the whole attention row, which may span more
    key-value blocks than this one. The probabilities of this block are then its share of the
    full softmax, and the returned gradients are this block's exact contribution.

    Args:
        grad_output: Gradient of the loss with respect to ``output``.
        query: ``[batch, query_tokens, query_heads, dim]``.
        key: ``[batch, kv_tokens, kv_heads, dim]``.
        value: ``[batch, kv_tokens, kv_heads, dim]``.
        output: Merged output ``[batch, query_tokens, query_heads, dim]``.
        log_sum_exp: Merged log-sum-exp ``[batch, query_heads, query_tokens]``.
        causal: Whether the block was evaluated with the causal mask.
        softmax_scale: Factor applied to the scores.

    Returns:
        Gradients with respect to ``query``, ``key`` and ``value`` in their dtypes.
    """
    kv_heads = key.shape[2]
    query_h = _split_heads(query, kv_heads)
    key_h = _split_heads(key, kv_heads)
    value_h = _split_heads(value, kv_heads)
    grad_output_h = _split_heads(grad_output, kv_heads)
    output_h = _split_heads(output, kv_heads)
    lse_h = _working(log_sum_exp).reshape(query_h.shape[:-1])
    grad_query = torch.empty_like(query_h)
    grad_key = torch.zeros_like(key_h)
    grad_value = torch.zeros_like(value_h)
    for first_row in range(0, query_h.shape[-2], _ROW_TILE):
        rows = slice(first_row, first_row + _ROW_TILE)
        query_rows = query_h[..., rows, :]
        scores = _tile_scores(query_rows, key_h, first_row, causal, softmax_scale)
        probabilities = torch.exp(scores - lse_h[..., rows].unsqueeze(-1))
        grad_rows = grad_output_h[..., rows, :]
        grad_value += torch.matmul(probabilities.transpose(-1, -2), grad_rows).sum(
            dim=2, keepdim=True
        )
        grad_scores = probabilities * (
            torch.matmul(grad_rows, value_h.transpose(-1, -2))
            - (grad_rows * output_h[..., rows, :]).sum(dim=-1, keepdim=True)
        )
        grad_query[..., rows, :] = torch.matmul(grad_scores, key_h) * softmax_scale
        grad_key += (
            torch.matmul(grad_scores.transpose(-1, -2), query_rows).sum(dim=2, keepdim=True)
            * softmax_scale
        )
    return (
        _merge_heads(grad_query).to(query.dtype).contiguous(),
        _merge_heads(grad_key).to(key.dtype).contiguous(),
        _merge_heads(grad_value).to(value.dtype).contiguous(),
    )


def merge_partial_states(
    output: Tensor, log_sum_exp: Tensor, partial_output: Tensor, partial_log_sum_exp: Tensor
) -> tuple[Tensor, Tensor]:
    """Merge two partial online-softmax states of the same queries.

    Each state is the normalized output over a set of key-value tokens and the log-sum-exp of
    the scores over that set. The sets must be disjoint. A state over no tokens has a
    log-sum-exp of ``-inf`` and merges as the identity, provided the other state is finite.

    Args:
        output: ``[..., heads, dim]`` output of the first state.
        log_sum_exp: ``[..., heads]`` log-sum-exp of the first state, in at least float32.
        partial_output: Output of the second state, same shape as ``output``.
        partial_log_sum_exp: Log-sum-exp of the second state, same shape as ``log_sum_exp``.

    Returns:
        The merged output, in the precision of the log-sum-exp, and the merged log-sum-exp.
    """
    merged_lse = torch.logaddexp(log_sum_exp, partial_log_sum_exp)
    weight = torch.exp(log_sum_exp - merged_lse).unsqueeze(-1)
    partial_weight = torch.exp(partial_log_sum_exp - merged_lse).unsqueeze(-1)
    return output * weight + partial_output * partial_weight, merged_lse
