# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Tree context-parallel attention against dense masked attention.

The expectation of every test is one dense attention over all tokens of a pass with a
token-level visibility mask, differentiated by autograd. The block kernels and the distributed
primitives must reproduce its outputs and gradients on the rows each rank owns.
"""

import pytest
import torch

from megatron.core.ops.attention.tree_cp.backends import select_block_attention
from megatron.core.ops.attention.tree_cp.communication import PointToPoint
from megatron.core.ops.attention.tree_cp.layout import (
    PROMPT_SEQUENCE,
    PassLayout,
    Segment,
    shard_sequence,
)
from megatron.core.ops.attention.tree_cp.primitives import (
    BlockKernels,
    ExchangeKV,
    MoveKVRing,
    MoveQ,
)
from megatron.core.ops.attention.tree_cp.reference import merge_partial_states
from tests.unit_tests.test_utilities import Utils

HEAD_DIM = 8
QUERY_HEADS = 4
KV_HEADS = 2
SCALE = HEAD_DIM**-0.5


def _dense_attention(query, key, value, visible):
    """Attention of ``[queries, heads, dim]`` over ``[keys, kv_heads, dim]`` under a mask."""
    group = query.shape[1] // key.shape[1]
    key = key.repeat_interleave(group, dim=1)
    value = value.repeat_interleave(group, dim=1)
    scores = torch.einsum("qhd,khd->hqk", query, key) * SCALE
    probabilities = scores.masked_fill(~visible, float("-inf")).softmax(dim=-1)
    return torch.einsum("hqk,khd->qhd", probabilities, value)


def _assert_close(actual, expected, tolerance):
    actual, expected = actual.detach().double(), expected.detach().double()
    scale = max(float(expected.abs().max()), 1.0)
    error = float((actual - expected).abs().max())
    assert error <= tolerance * scale, f"max error {error:.3e} against scale {scale:.3e}"


@pytest.mark.parametrize("backend", ["torch", "flash"])
def test_block_kernels_split_an_attention_row_exactly(backend):
    """Two blocks evaluated separately merge into the dense output and split its gradient."""
    if backend == "flash":
        pytest.importorskip("flash_attn.flash_attn_interface")
        dtype, tolerance = torch.bfloat16, 3e-2
    else:
        dtype, tolerance = torch.float64, 1e-10
    forward, backward = select_block_attention(backend)
    device = torch.device("cuda")
    generator = torch.Generator().manual_seed(7)

    def draw(tokens, heads):
        values = torch.randn(tokens, heads, HEAD_DIM, generator=generator, dtype=torch.float64)
        return values.to(device=device, dtype=dtype)

    tokens, earlier = 33, 21
    query, grad_output = draw(tokens, QUERY_HEADS), draw(tokens, QUERY_HEADS)
    earlier_key, earlier_value = draw(earlier, KV_HEADS), draw(earlier, KV_HEADS)
    own_key, own_value = draw(tokens, KV_HEADS), draw(tokens, KV_HEADS)

    # Expectation: one attention over the earlier block (fully visible) and the own block (causal).
    leaves = [
        tensor.double().requires_grad_(True)
        for tensor in (query, earlier_key, earlier_value, own_key, own_value)
    ]
    visible = torch.cat(
        [
            torch.ones(tokens, earlier, dtype=torch.bool, device=device),
            torch.ones(tokens, tokens, dtype=torch.bool, device=device).tril(),
        ],
        dim=1,
    )
    expected = _dense_attention(
        leaves[0], torch.cat([leaves[1], leaves[3]]), torch.cat([leaves[2], leaves[4]]), visible
    )
    expected_grads = torch.autograd.grad((expected * grad_output.double()).sum(), leaves)

    partial, partial_lse = forward(
        query[None], earlier_key[None], earlier_value[None], False, SCALE
    )
    own, own_lse = forward(query[None], own_key[None], own_value[None], True, SCALE)
    output, log_sum_exp = merge_partial_states(
        partial, partial_lse.transpose(1, 2), own, own_lse.transpose(1, 2)
    )
    _assert_close(output[0], expected, tolerance)

    merged = (grad_output[None], output.to(dtype), log_sum_exp.transpose(1, 2).contiguous())
    grad_query, grad_earlier_key, grad_earlier_value = backward(
        merged[0], query[None], earlier_key[None], earlier_value[None], *merged[1:], False, SCALE
    )
    own_grad_query, grad_own_key, grad_own_value = backward(
        merged[0], query[None], own_key[None], own_value[None], *merged[1:], True, SCALE
    )
    actual_grads = (
        grad_query.double() + own_grad_query.double(),
        grad_earlier_key,
        grad_earlier_value,
        grad_own_key,
        grad_own_value,
    )
    for actual, expected_grad in zip(actual_grads, expected_grads):
        _assert_close(actual[0], expected_grad, tolerance)


def _ownership(world, placed):
    """Per-rank segment tuples from ``(rank, segment)`` pairs."""
    ownership = [[] for _ in range(world)]
    for rank, segment in placed:
        ownership[rank].append(segment)
    return tuple(tuple(segments) for segments in ownership)


def _shard(lane, sequence, start, length, zigzag=True):
    """``(rank, segment)`` pairs of one sequence sharded over a lane."""
    shards = shard_sequence(sequence, start, length, len(lane), zigzag)
    return [(rank, segment) for rank, segments in zip(lane, shards) for segment in segments]


def _pairs_of_ranks(world):
    """Lanes of two ranks, or one lane when the world is smaller."""
    size = 2 if world >= 2 else 1
    return tuple(tuple(range(first, first + size)) for first in range(0, world, size))


def _flat_ring(world):
    """Two unrelated sequences on one ring, zigzag sharded: ordinary ring context parallelism."""
    lane = tuple(range(world))
    placed = _shard(lane, 0, 0, 4 * world + 3) + _shard(lane, 1, 0, 2 * world + 1)
    return PassLayout(_ownership(world, placed), (lane,)), MoveKVRing, False


def _prefill_lanes(world):
    """Every lane holds its own copy of the prompt: lanes must not read each other."""
    lanes = _pairs_of_ranks(world)
    placed = [pair for lane in lanes for pair in _shard(lane, PROMPT_SEQUENCE, 0, 7)]
    return PassLayout(_ownership(world, placed), lanes), MoveKVRing, False


def _replay(world, prompt_lanes):
    """Two branches per lane after an 11-token prompt cached on ``prompt_lanes``."""
    lanes = _pairs_of_ranks(world)
    placed = []
    for index, lane in enumerate(lanes):
        placed += _shard(lane, 2 * index, 11, 5 + index)
        placed += _shard(lane, 2 * index + 1, 11, 9, zigzag=False)
    prompt = [pair for lane in prompt_lanes for pair in _shard(lane, PROMPT_SEQUENCE, 0, 11)]
    return PassLayout(_ownership(world, placed), lanes, _ownership(world, prompt))


def _lane_ring_replay(world):
    """TreeMoveKV: branches and a prompt copy rotate inside each lane."""
    return _replay(world, _pairs_of_ranks(world)), MoveKVRing, False


def _move_q_replay(world):
    """MoveQ: one prompt copy stays sharded over all ranks and the queries visit it."""
    return _replay(world, (tuple(range(world)),)), MoveQ, True


def _scattered_blocks(world):
    """Prompt and branch blocks placed freely, read through direct key-value exchange."""
    lane = tuple(range(world))
    placed = _shard(lane, PROMPT_SEQUENCE, 0, 2 * world + 3, zigzag=False)
    for branch in range(3):
        placed.append(((branch + 1) % world, Segment(branch, 2 * world + 3, 4)))
        placed.append(((branch + 2) % world, Segment(branch, 2 * world + 7, 3 + branch)))
        placed.append(((branch + 1) % world, Segment(branch, 2 * world + 10 + branch, 2)))
    return PassLayout(_ownership(world, placed), (lane,)), ExchangeKV, False


def _block_replay(world):
    """Branch blocks placed freely after a prompt cached on the ring; both are exchanged."""
    lane = tuple(range(world))
    placed = []
    # Enough branches for every rank to own a block, whatever the world size.
    for branch in range(max(3, world - 1)):
        placed.append(((branch + 1) % world, Segment(branch, 11, 4)))
        placed.append(((branch + 2) % world, Segment(branch, 15, 3 + branch)))
        placed.append(((branch + 1) % world, Segment(branch, 18 + branch, 2)))
    prompt = _shard(lane, PROMPT_SEQUENCE, 0, 11)
    layout = PassLayout(_ownership(world, placed), (lane,), _ownership(world, prompt))
    return layout, ExchangeKV, False


@pytest.mark.parametrize(
    "build",
    [
        _flat_ring,
        _prefill_lanes,
        _lane_ring_replay,
        _move_q_replay,
        _scattered_blocks,
        _block_replay,
    ],
)
def test_primitive_matches_dense_attention(build):
    """Outputs and gradients of every rank equal those of one dense attention over the pass."""
    Utils.initialize_distributed()
    world = torch.distributed.get_world_size()
    rank = torch.distributed.get_rank()
    device = torch.device("cuda")
    layout, primitive, prompt_crosses_lanes = build(world)

    # Every rank draws the tensors of all ranks from the same seed.
    generator = torch.Generator().manual_seed(11)

    def draw(tokens, heads):
        values = torch.randn(tokens, heads, HEAD_DIM, generator=generator, dtype=torch.float64)
        return values.to(device).requires_grad_(True)

    tokens = [layout.token_count(owner) for owner in range(world)]
    cached = [layout.prompt_count(owner) for owner in range(world)]
    query = [draw(count, QUERY_HEADS) for count in tokens]
    key = [draw(count, KV_HEADS) for count in tokens]
    value = [draw(count, KV_HEADS) for count in tokens]
    prompt_key = [draw(count, KV_HEADS) for count in cached]
    prompt_value = [draw(count, KV_HEADS) for count in cached]
    grad_output = [draw(count, QUERY_HEADS).detach() for count in tokens]

    # Token-level description of the pass: lane, sequence and position of every row.
    lane_of = {owner: index for index, lane in enumerate(layout.lanes) for owner in lane}

    def describe(ownership):
        rows = [
            (lane_of.get(owner, -1), segment.sequence, position)
            for owner, segments in enumerate(ownership)
            for segment in segments
            for position in range(segment.start, segment.stop)
        ]
        table = torch.tensor(rows, device=device).reshape(-1, 3)
        return table[:, 0], table[:, 1], table[:, 2]

    lane, sequence, position = describe(layout.tokens)
    visible = (
        (lane[:, None] == lane[None, :])
        & ((sequence[None, :] == sequence[:, None]) | (sequence[None, :] == PROMPT_SEQUENCE))
        & (position[None, :] <= position[:, None])
    )
    if layout.prompt is not None:
        holder_lane, _, _ = describe(layout.prompt)
        reads_cache = (lane[:, None] == holder_lane[None, :]) | prompt_crosses_lanes
        visible = torch.cat([visible, reads_cache], dim=1)
    expected = _dense_attention(
        torch.cat(query), torch.cat(key + prompt_key), torch.cat(value + prompt_value), visible
    )
    leaves = (query[rank], key[rank], value[rank], prompt_key[rank], prompt_value[rank])
    expected_grads = torch.autograd.grad((expected * torch.cat(grad_output)).sum(), leaves)
    first_row = sum(tokens[:rank])
    expected = expected[first_row : first_row + tokens[rank]].detach()

    if rank not in layout.ranks:
        return
    kernels = BlockKernels(*select_block_attention("torch"), SCALE)
    link = PointToPoint(torch.distributed.group.WORLD)
    operation = primitive(layout, rank, kernels, link, device)
    local = [tensor.detach() for tensor in leaves]
    if layout.prompt is None:
        local[3] = local[4] = None
    output, log_sum_exp = operation.forward(*local)
    actual_grads = operation.backward(grad_output[rank], *local, output, log_sum_exp)

    _assert_close(output, expected, 1e-10)
    for actual, expected_grad in zip(actual_grads, expected_grads):
        if actual is not None:
            _assert_close(actual, expected_grad, 1e-10)
    if primitive is MoveQ and world > 1:
        assert link.stats.reduction_bytes_sent > 0
    assert (link.stats.bytes_sent > 0) == (world > 1)
