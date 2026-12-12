# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Replay trees: grid assignment, planning, block placement and plan-driven execution."""

import itertools
import re
import zlib

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.context_parallel.tree.block_placement import place_blocks
from megatron.core.context_parallel.tree.engine import PipelineNeighbors, TreeReplayEngine
from megatron.core.context_parallel.tree.plan import ReplayPlan, ReplayPrimitive
from megatron.core.context_parallel.tree.planner import (
    AttentionShape,
    ClusterProfile,
    ReplayPlanner,
    assign_grid,
    flattened_ring_plan,
    grid_cost,
    prompt_reuse_ring_plan,
)
from megatron.core.context_parallel.tree.schedule import TreeReplayForwardStep
from megatron.core.context_parallel.tree.specs import with_tree_attention
from megatron.core.context_parallel.tree.tree import ReplayTree
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.ops.attention.tree_cp.layout import PROMPT_SEQUENCE
from megatron.core.ops.norm.torch_norm import WrappedTorchNorm
from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.transformer_block import (
    TransformerBlockSubmodules,
    get_num_layers_to_build,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

VOCAB = 61
QWEN_7B = AttentionShape(layers=28, query_heads=28, kv_heads=4, head_dim=128)


def _is_grid(placement, units, rounds, lanes):
    placed = sorted(unit for round_lanes in placement for lane in round_lanes for unit in lane)
    return (
        placed == list(range(units))
        and len(placement) == rounds
        and all(len(round_lanes) == lanes and all(round_lanes) for round_lanes in placement)
    )


@pytest.mark.parametrize("rounds,lanes", [(1, 3), (2, 2), (3, 1), (2, 3)])
def test_assign_grid_minimizes_the_sum_of_round_makespans(rounds, lanes):
    """The exact placement equals brute force; the greedy one is a valid grid, never better."""
    weights = [7.0, 3.0, 9.0, 2.0, 5.0, 4.0]
    best = min(
        grid_cost(weights, grid)
        for cells in itertools.product(range(rounds * lanes), repeat=len(weights))
        if len(set(cells)) == rounds * lanes
        for grid in [
            tuple(
                tuple(
                    tuple(unit for unit, cell in enumerate(cells) if cell == index * lanes + lane)
                    for lane in range(lanes)
                )
                for index in range(rounds)
            )
        ]
    )
    exact = assign_grid(weights, rounds, lanes)
    assert _is_grid(exact, len(weights), rounds, lanes)
    assert grid_cost(weights, exact) == best
    greedy = assign_grid(weights, rounds, lanes, max_exact_units=0)
    assert _is_grid(greedy, len(weights), rounds, lanes)
    assert grid_cost(weights, greedy) >= best


def test_planner_switches_primitive_with_the_prompt_response_ratio():
    """Short trees stay fused, long responses get lane-local rings, long prompts move queries."""
    planner = ReplayPlanner(QWEN_7B, ClusterProfile(), group_size=8)

    tiny = planner.plan(48, [24] * 8).plan
    assert tiny.primitive is ReplayPrimitive.RING

    response_heavy = planner.plan(600, [12000] * 8).plan
    assert response_heavy.primitive is ReplayPrimitive.TREE_MOVE_KV
    assert response_heavy.lanes > 1

    prompt_heavy = planner.plan(120000, [400] * 8).plan
    assert prompt_heavy.primitive is ReplayPrimitive.MOVE_Q
    assert prompt_heavy.degree == 8


def test_planner_adds_rounds_to_fit_memory():
    """A tight memory limit trades replay rounds for peak memory, then rules every plan out."""
    profile = ClusterProfile(token_bytes=1.0e6)
    lengths = [12000] * 8
    free = ReplayPlanner(QWEN_7B, profile, group_size=8).plan(600, lengths)
    limit = 0.6 * free.estimate.peak_bytes
    tight = ReplayPlanner(
        QWEN_7B, ClusterProfile(token_bytes=1.0e6, memory_bytes=limit), group_size=8
    ).plan(600, lengths)
    assert tight.estimate.peak_bytes <= limit
    assert tight.plan.rounds > free.plan.rounds
    assert tight.estimate.seconds >= free.estimate.seconds
    with pytest.raises(ValueError, match="No feasible plan"):
        ReplayPlanner(
            QWEN_7B, ClusterProfile(token_bytes=1.0e6, memory_bytes=1.0e6), group_size=8
        ).plan(600, lengths)
    # Rounds that overlap do not share memory, so more rounds cannot help.
    overlapped = ReplayPlanner(QWEN_7B, profile, group_size=8, overlap_passes=True)
    rounds = tight.plan
    assert rounds.rounds > 1
    assert (
        overlapped.estimate(rounds, 600, [length - 1 for length in lengths]).peak_bytes
        > tight.estimate.peak_bytes
    )


def _covered(plan, prompt_length):
    """End of the tokens a block plan owns per sequence; fails on a gap or an overlap."""
    covered = {}
    for sequence, start, stop in sorted(
        (segment.sequence, segment.start, segment.stop)
        for segments in plan.ownership
        for segment in segments
    ):
        assert covered.get(sequence, 0 if sequence == PROMPT_SEQUENCE else prompt_length) == start
        covered[sequence] = stop
    return covered


def test_planner_adds_rounds_to_overlap_pipeline_stages():
    """Overlapped passes advance through pipeline stages together, so rounds shorten a tree."""
    profile = ClusterProfile(
        kv_byte_seconds=1.0e-12, query_byte_seconds=1.0e-12, reduction_byte_seconds=1.0e-12
    )
    lengths = [20001] * 8
    replay = [length - 1 for length in lengths]
    one_stage = ReplayPlanner(QWEN_7B, profile, group_size=8, overlap_passes=True)
    four_stages = ReplayPlanner(
        QWEN_7B, profile, group_size=8, overlap_passes=True, pipeline_stages=4
    )
    single, staged = one_stage.plan(64, lengths), four_stages.plan(64, lengths)
    assert single.plan.rounds == 1 < staged.plan.rounds
    assert staged.estimate.seconds < four_stages.estimate(single.plan, 64, replay).seconds
    # The rounds of equal branches take the same time: a flow shop of four identical stages
    # adds three times the longest pass to the sum of the passes.
    summed = one_stage.estimate(staged.plan, 64, replay)
    longest = max(summed.prefill_seconds, summed.replay_seconds / staged.plan.rounds)
    assert staged.estimate.seconds == pytest.approx((summed.seconds + 3 * longest) / 4)
    assert staged.estimate.prefill_seconds + staged.estimate.replay_seconds == pytest.approx(
        staged.estimate.seconds
    )
    # One pass is paid once per stage whatever the stages do.
    fused = flattened_ring_plan(8)
    assert four_stages.estimate(fused, 64, replay).seconds == pytest.approx(
        one_stage.estimate(fused, 64, replay).seconds
    )
    with pytest.raises(ValueError, match="overlapped passes"):
        ReplayPlanner(QWEN_7B, profile, group_size=8, pipeline_stages=4)


@pytest.mark.parametrize("split", [False, True])
def test_place_blocks_covers_the_tree_with_balanced_ranks(split):
    """Every token is owned once and no rank exceeds the work cap by more than one block."""
    prompt_length, replay_lengths, block = 5000, [3000, 700, 1900, 2500], 256
    plan = place_blocks(
        prompt_length, replay_lengths, degree=4, block_tokens=block, pair_work=0.0, split=split
    )
    assert plan.split == split
    covered = _covered(plan, prompt_length)
    # A split plan leaves the prompt to the prefill pass.
    assert covered.pop(PROMPT_SEQUENCE, None) == (None if split else prompt_length)
    assert covered == {
        branch: prompt_length + length for branch, length in enumerate(replay_lengths)
    }
    tokens = [sum(segment.length for segment in segments) for segments in plan.ownership]
    assert max(tokens) <= 1.05 * sum(tokens) / 4 + block


def _seed_parameters(model, layer_offset=0):
    """Give every rank and every pipeline layout the same parameters, drawn per global name."""
    for name, parameter in model.named_parameters():
        global_name = re.sub(
            r"decoder\.layers\.(\d+)\.",
            lambda match: f"decoder.layers.{int(match.group(1)) + layer_offset}.",
            name,
        )
        generator = torch.Generator().manual_seed(zlib.crc32(global_name.encode()))
        values = torch.randn(parameter.shape, generator=generator, dtype=torch.float64)
        parameter.data.copy_(0.3 * values + (1.0 if "norm" in name and "weight" in name else 0.0))
    return model


def _build_model(layers=2):
    config = TransformerConfig(
        num_layers=layers,
        hidden_size=32,
        num_attention_heads=4,
        num_query_groups=2,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        use_cpu_initialization=True,
        pipeline_model_parallel_size=parallel_state.get_pipeline_model_parallel_world_size(),
        pipeline_dtype=torch.float64,
        variable_seq_lengths=True,
    )
    stage = parallel_state.get_pipeline_model_parallel_rank()
    # Torch norms and the eager kernels keep the whole model differentiable in float64.
    layer_spec = with_tree_attention(get_gpt_layer_local_spec(), "torch")
    model = GPTModel(
        config=config,
        transformer_layer_spec=TransformerBlockSubmodules(
            layer_specs=[layer_spec] * get_num_layers_to_build(config), layer_norm=WrappedTorchNorm
        ),
        vocab_size=VOCAB,
        max_sequence_length=512,
        pre_process=stage == 0,
        post_process=stage == parallel_state.get_pipeline_model_parallel_world_size() - 1,
        position_embedding_type="rope",
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    return model.cuda().double()


def _tree(world, variant=0):
    """A tree with ``2 * world`` replayed branches of different lengths and a one-token branch."""
    generator = torch.Generator().manual_seed(5 + variant)
    lengths = [1] + [5 + (3 * branch + variant) % 7 for branch in range(2 * world)]
    return ReplayTree(
        prompt=torch.randint(VOCAB, (23 + 2 * variant,), generator=generator),
        responses=tuple(torch.randint(VOCAB, (length,), generator=generator) for length in lengths),
        weights=tuple(0.25 * (branch % 5) - 0.5 for branch in range(len(lengths))),
    )


def _flattened_loss(model, tree):
    """Weighted negative log-likelihood of the responses, one whole trajectory at a time."""
    device = next(model.parameters()).device
    loss = 0.0
    for response, weight in zip(tree.responses, tree.weights):
        ids = torch.cat([tree.prompt, response[:-1]]).to(device)
        positions = torch.arange(ids.numel(), device=device)
        hidden = model.embedding(input_ids=ids[None], position_ids=positions[None])
        hidden = model.decoder(
            hidden_states=hidden,
            attention_mask=None,
            rotary_pos_emb=model.rotary_pos_emb.get_emb(ids.numel()),
        )
        logits, _ = model.output_layer(hidden[tree.prompt_length - 1 :])
        loss = loss + weight * torch.nn.functional.cross_entropy(
            logits[:, 0], response.to(device), reduction="sum"
        )
    return loss


def _plans(world, tree):
    replay = tree.replay_lengths
    replayed = [branch for branch, length in enumerate(replay) if length > 0]
    half = max(world // 2, 1)
    return {
        "flattened_ring": flattened_ring_plan(world),
        "flattened_ring_micro_batches": flattened_ring_plan(world, trajectories_per_pass=2),
        "prompt_reuse_ring": prompt_reuse_ring_plan(world, replay),
        # One rank per lane, two rounds: every branch stays on one rank.
        "lane_rings": ReplayPlan(
            world,
            ReplayPrimitive.TREE_MOVE_KV,
            2,
            world,
            tuple(
                tuple((replayed[index * world + lane],) for lane in range(world))
                for index in range(2)
            ),
        ),
        "move_q": ReplayPlan(
            world,
            ReplayPrimitive.MOVE_Q,
            2,
            half,
            tuple(
                tuple(
                    tuple(replayed[index * world : (index + 1) * world][lane::half])
                    for lane in range(half)
                )
                for index in range(2)
            ),
            zigzag=False,
        ),
        "blocks": place_blocks(tree.prompt_length, replay, world, block_tokens=4),
        "split_blocks": place_blocks(tree.prompt_length, replay, world, block_tokens=4, split=True),
        "planned": ReplayPlanner(
            AttentionShape(layers=2, query_heads=4, kv_heads=2, head_dim=8, value_bytes=8),
            ClusterProfile(),
            world,
        )
        .plan(tree.prompt_length, tree.response_lengths)
        .plan,
    }


def _summed(values, group):
    values = values.clone()
    torch.distributed.all_reduce(values, group=group)
    return values


@pytest.mark.parametrize(
    "name",
    [
        "flattened_ring",
        "flattened_ring_micro_batches",
        "prompt_reuse_ring",
        "lane_rings",
        "move_q",
        "blocks",
        "split_blocks",
        "planned",
    ],
)
def test_engine_reproduces_flattened_training(name):
    """Loss and parameter gradients of every plan equal those of flattened trajectories."""
    Utils.initialize_model_parallel(1, 1)
    try:
        world = torch.distributed.get_world_size()
        group = parallel_state.get_data_parallel_group()
        model = _seed_parameters(_build_model())
        tree = _tree(world)
        parameters = list(model.parameters())

        expected_loss = _flattened_loss(model, tree)
        expected = torch.autograd.grad(expected_loss, parameters)

        engine = TreeReplayEngine(model, group)
        result = engine.run(tree, _plans(world, tree)[name])
        loss = _summed(torch.tensor([result.loss], dtype=torch.float64, device="cuda"), group)
        targets = _summed(torch.tensor([result.targets], device="cuda"), group)

        assert int(targets) == tree.target_count
        torch.testing.assert_close(loss[0], expected_loss.detach(), rtol=1e-10, atol=1e-10)
        for parameter, expected_grad in zip(parameters, expected):
            grad = torch.zeros_like(parameter) if parameter.grad is None else parameter.grad
            torch.testing.assert_close(_summed(grad, group), expected_grad, rtol=1e-8, atol=1e-9)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("overlap_passes", [False, True])
@pytest.mark.parametrize(
    "name",
    ["flattened_ring_micro_batches", "prompt_reuse_ring", "lane_rings", "move_q", "split_blocks"],
)
def test_engine_reproduces_flattened_training_across_pipeline_stages(name, overlap_passes):
    """Two pipeline stages that exchange activations give the gradients of the whole model."""
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() % 2 != 0:
        pytest.skip("needs an even number of ranks")
    Utils.initialize_model_parallel(1, 1)
    try:
        world = torch.distributed.get_world_size()
        if world % 2 != 0:
            pytest.skip("needs an even number of ranks")
        degree = world // 2
        tree = _tree(degree)
        whole = _seed_parameters(_build_model())
        expected = dict(
            zip(
                (name for name, _ in whole.named_parameters()),
                torch.autograd.grad(_flattened_loss(whole, tree), list(whole.parameters())),
            )
        )
    finally:
        Utils.destroy_model_parallel()

    Utils.initialize_model_parallel(1, 2)
    try:
        group = parallel_state.get_data_parallel_group()
        stage = parallel_state.get_pipeline_model_parallel_rank()
        model = _seed_parameters(_build_model(), layer_offset=stage)
        neighbors = PipelineNeighbors(
            parallel_state.get_pipeline_model_parallel_group(),
            previous=None if stage == 0 else 0,
            next=None if stage == 1 else 1,
        )
        engine = TreeReplayEngine(model, group, neighbors, overlap_passes=overlap_passes)
        engine.run(tree, _plans(degree, tree)[name])
        for parameter_name, parameter in model.named_parameters():
            global_name = parameter_name.replace("layers.0.", f"layers.{stage}.")
            grad = torch.zeros_like(parameter) if parameter.grad is None else parameter.grad
            torch.testing.assert_close(
                _summed(grad, group), expected[global_name], rtol=1e-8, atol=1e-9
            )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("stages", [1, 2])
def test_megatron_schedules_replay_trees_as_micro_batches(stages):
    """A tree per micro-batch under Megatron's forward-backward functions, without pipelining
    and in the 1F1B order, gives the mean over the trees of the per-token loss gradients."""
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() % stages != 0:
        pytest.skip("the ranks do not divide into the stages")
    Utils.initialize_model_parallel(1, 1)
    try:
        world = torch.distributed.get_world_size()
        if world % stages != 0:
            pytest.skip("the ranks do not divide into the stages")
        degree = world // stages
        trees = [_tree(degree, variant) for variant in range(3)]
        whole = _seed_parameters(_build_model())
        losses = [_flattened_loss(whole, tree) for tree in trees]
        mean_loss = sum(loss / tree.target_count for loss, tree in zip(losses, trees)) / len(trees)
        expected = dict(
            zip(
                (name for name, _ in whole.named_parameters()),
                torch.autograd.grad(mean_loss, list(whole.parameters())),
            )
        )
        losses = [float(loss) for loss in losses]
    finally:
        Utils.destroy_model_parallel()

    Utils.initialize_model_parallel(1, stages)
    try:
        group = parallel_state.get_data_parallel_group()
        stage = parallel_state.get_pipeline_model_parallel_rank()
        model = _seed_parameters(_build_model(), layer_offset=stage)
        names = ["prompt_reuse_ring", "move_q", "split_blocks"]
        batches = [(tree, _plans(degree, tree)[name]) for tree, name in zip(trees, names)]
        reports = get_forward_backward_func()(
            forward_step_func=TreeReplayForwardStep(group),
            data_iterator=iter(batches),
            model=[model],
            num_microbatches=len(batches),
            seq_length=1,
            micro_batch_size=1,
            forward_only=False,
        )
        for parameter_name, parameter in model.named_parameters():
            global_name = parameter_name
            if stages > 1:
                global_name = parameter_name.replace("layers.0.", f"layers.{stage}.")
            grad = torch.zeros_like(parameter) if parameter.grad is None else parameter.grad
            torch.testing.assert_close(
                _summed(grad, group) / degree, expected[global_name], rtol=1e-8, atol=1e-9
            )
        if stage == stages - 1:
            assert len(reports) == len(trees)
            for report, loss, tree in zip(reports, losses, trees):
                total = _summed(report["lm loss"], group)
                torch.testing.assert_close(float(total[0]), loss, rtol=1e-10, atol=1e-10)
                assert int(total[1]) == tree.target_count
    finally:
        Utils.destroy_model_parallel()
