# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Bit-exact replay of the FlashAttention block kernels of tree context-parallel attention."""

import pytest
import torch

from megatron.core.ops.attention.tree_cp.flash_kernels import (
    flash_block_attention_backward,
    flash_block_attention_forward,
)
from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_replays_bit_exact,
    seeded,
)

pytestmark = pytest.mark.single_rank

QUERY_HEADS, KV_HEADS, HEAD_DIM = 8, 2, 64


def _block(query, key, value, grad_output, causal):
    """Forward of one block and the deterministic backward against its own row state."""
    scale = HEAD_DIM**-0.5
    output, log_sum_exp = flash_block_attention_forward(query, key, value, causal, scale)
    grad_query, grad_key, grad_value = flash_block_attention_backward(
        grad_output, query, key, value, output, log_sum_exp, causal, scale, deterministic=True
    )
    return output, log_sum_exp, grad_query, grad_key, grad_value


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashAttention needs CUDA")
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("batch", [1, 3])
def test_flash_block_attention_replay(causal, batch):
    pytest.importorskip("flash_attn.flash_attn_interface")
    seeded()
    query_tokens = CONTENTION_TOKENS // 2
    # A causal block is a sequence against itself; any other block has its own key-values.
    key_tokens = query_tokens if causal else CONTENTION_TOKENS

    def sample(tokens, heads):
        return torch.randn(batch, tokens, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16)

    inputs = (
        sample(query_tokens, QUERY_HEADS),
        sample(key_tokens, KV_HEADS),
        sample(key_tokens, KV_HEADS),
        sample(query_tokens, QUERY_HEADS),
        causal,
    )
    outputs, _ = assert_replays_bit_exact(
        _block, inputs, backward=False, contention=True, what="tree CP FlashAttention block"
    )
    assert all(bool(tensor.isfinite().all()) for tensor in outputs.values())
