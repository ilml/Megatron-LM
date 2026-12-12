# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Train a small GPT on replay trees under every kind of tree context-parallel plan.

Run with four GPUs using ``python -m torch.distributed.run --nproc-per-node=4
-m tests.functional_tests.test_cases.gpt.gpt_tree_cp_replay.test_training``.
Two pipeline stages hold two replicas each, and the replicas of a stage execute a tree
together. Every plan starts from the same parameters and takes the same optimizer steps on
the same trees, once through Megatron's 1F1B forward-backward function and once through the
replay engine's own pass loop. The in-run reference is stock Megatron training of the
flattened prompt-response sequences, on a model without tree attention; no dataset,
checkpoint, or stored golden values are required.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Callable

import torch

from megatron.core import parallel_state
from megatron.core.context_parallel.tree.block_placement import place_blocks
from megatron.core.context_parallel.tree.engine import PipelineNeighbors, TreeReplayEngine
from megatron.core.context_parallel.tree.plan import BlockPlan, ReplayPlan, ReplayPrimitive
from megatron.core.context_parallel.tree.planner import (
    AttentionShape,
    ClusterProfile,
    ReplayPlanner,
    flattened_ring_plan,
    prompt_reuse_ring_plan,
)
from megatron.core.context_parallel.tree.schedule import TreeReplayForwardStep
from megatron.core.context_parallel.tree.specs import with_tree_attention
from megatron.core.context_parallel.tree.tree import ReplayTree
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig

VOCABULARY = 512
STAGES = 2
LAYERS, HIDDEN, HEADS, KV_HEADS, HEAD_DIM = 4, 256, 8, 2, 32
# (prompt length, response lengths): two prompt-heavy and two response-heavy trees. One
# branch is a single token: it is predicted from the prompt and feeds nothing to replay.
TREE_SHAPES = (
    (768, (40, 56, 33, 64)),
    (24, (300, 180, 260, 220)),
    (512, (90, 1, 120, 70)),
    (48, (150, 400, 90, 310)),
)
TREES_PER_STEP = 2

Plan = ReplayPlan | BlockPlan
Step = Callable[[int], tuple[float, int]]


def _build_model(tree_attention: bool) -> DistributedDataParallel:
    """This rank's pipeline stage in bfloat16; replicas of a stage draw the same parameters."""
    torch.manual_seed(1234)
    model_parallel_cuda_manual_seed(1234)
    stage = parallel_state.get_pipeline_model_parallel_rank()
    config = TransformerConfig(
        num_layers=LAYERS,
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        num_query_groups=KV_HEADS,
        kv_channels=HEAD_DIM,
        ffn_hidden_size=4 * HIDDEN,
        normalization="RMSNorm",
        activation_func=torch.nn.functional.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        pipeline_model_parallel_size=STAGES,
        # Trees and plans differ in the number of rows a stage sends to the next.
        variable_seq_lengths=True,
    )
    spec = get_gpt_layer_with_transformer_engine_spec()
    model = GPTModel(
        config=config,
        transformer_layer_spec=with_tree_attention(spec) if tree_attention else spec,
        vocab_size=VOCABULARY,
        max_sequence_length=2048,
        pre_process=stage == 0,
        post_process=stage == STAGES - 1,
        position_embedding_type="rope",
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    return DistributedDataParallel(
        config=config,
        ddp_config=DistributedDataParallelConfig(grad_reduce_in_fp32=True),
        module=model.cuda().bfloat16(),
    )


def _trees() -> list[ReplayTree]:
    """The same trees on every rank."""
    trees = []
    for seed, (prompt_length, response_lengths) in enumerate(TREE_SHAPES):
        generator = torch.Generator().manual_seed(seed)
        trees.append(
            ReplayTree(
                prompt=torch.randint(VOCABULARY, (prompt_length,), generator=generator),
                responses=tuple(
                    torch.randint(VOCABULARY, (length,), generator=generator)
                    for length in response_lengths
                ),
                # Positive, as in a likelihood objective: training has to lower the loss.
                weights=tuple(
                    (0.5 + torch.rand(len(response_lengths), generator=generator)).tolist()
                ),
            )
        )
    return trees


def _plans(tree: ReplayTree, ranks: int) -> dict[str, Plan]:
    """One plan of every kind for a tree on ``ranks`` replicas."""
    replay = tree.replay_lengths
    replayed = tuple(branch for branch, length in enumerate(replay) if length > 0)
    planner = ReplayPlanner(
        AttentionShape(LAYERS, HEADS, KV_HEADS, HEAD_DIM),
        ClusterProfile(),
        ranks,
        overlap_passes=True,
    )
    return {
        "flattened_ring": flattened_ring_plan(ranks),
        "prompt_reuse_ring": prompt_reuse_ring_plan(ranks, replay),
        # One lane per rank: no key-value leaves its rank during replay.
        "lane_rings": ReplayPlan(
            ranks,
            ReplayPrimitive.TREE_MOVE_KV,
            1,
            ranks,
            (tuple(replayed[lane::ranks] for lane in range(ranks)),),
        ),
        # Two replay rounds over all ranks.
        "move_q": ReplayPlan(
            ranks,
            ReplayPrimitive.MOVE_Q,
            2,
            1,
            tuple((replayed[index::2],) for index in range(2)),
            zigzag=False,
        ),
        "blocks": place_blocks(tree.prompt_length, replay, ranks, block_tokens=64),
        "split_blocks": place_blocks(
            tree.prompt_length, replay, ranks, block_tokens=64, split=True
        ),
        "planned": planner.plan(tree.prompt_length, tree.response_lengths).plan,
    }


def _flattened_batch(tree: ReplayTree, branches: list[int], scale: float) -> tuple:
    """Trajectories ``branches`` as a right-padded Megatron batch with a weighted loss mask."""
    length = tree.prompt_length + max(tree.replay_lengths[branch] for branch in branches)
    tokens = torch.zeros(len(branches), length, dtype=torch.long, device="cuda")
    labels = torch.zeros_like(tokens)
    mask = torch.zeros(len(branches), length, device="cuda")
    for row, branch in enumerate(branches):
        response = tree.responses[branch].cuda()
        end = tree.prompt_length + response.numel() - 1
        tokens[row, :end] = torch.cat([tree.prompt.cuda(), response[:-1]])
        labels[row, tree.prompt_length - 1 : end] = response
        mask[row, tree.prompt_length - 1 : end] = tree.weights[branch]
    return tokens, labels, mask, scale


def _flattened_forward_step(data_iterator, model, *_):
    """Stock ``forward_step_func``: token losses of a batch, weighted by its loss mask."""
    tokens, labels, mask, scale = next(data_iterator)
    positions = torch.arange(tokens.shape[1], device=tokens.device).expand_as(tokens)
    output = model(tokens, positions, None, labels=labels)

    def loss_function(losses):
        loss = (losses.float() * mask).sum()
        return scale * loss, {"lm loss": loss.detach().double().reshape(1)}

    return output, loss_function


def _schedule(model, forward_step, batches: list) -> float:
    """Run the micro-batches through Megatron's schedule; returns this rank's loss sum."""
    reports = get_forward_backward_func()(
        forward_step_func=forward_step,
        data_iterator=iter(batches),
        model=[model],
        num_microbatches=len(batches),
        seq_length=1,
        micro_batch_size=1,
        forward_only=False,
    )
    return sum(float(report["lm loss"][0]) for report in reports)


def _train(model: DistributedDataParallel, initial: list, steps: int, run: Step) -> list[float]:
    """Optimizer steps from the initial parameters; returns the mean token loss of each step.

    ``run(index)`` backpropagates the trees of step ``index`` and returns this rank's loss
    sum and the number of predicted tokens.
    """
    with torch.no_grad():
        for parameter, saved in zip(model.parameters(), initial):
            parameter.copy_(saved)
    optimizer = get_megatron_optimizer(
        OptimizerConfig(optimizer="adam", lr=1e-4, weight_decay=0.0, bf16=True, clip_grad=1.0),
        [model],
    )
    losses = []
    for index in range(steps):
        model.zero_grad_buffer()
        optimizer.zero_grad()
        loss, targets = run(index)
        finalize_model_grads([model])
        optimizer.step()
        total = torch.tensor([loss], dtype=torch.float64, device="cuda")
        torch.distributed.all_reduce(total)
        losses.append(total.item() / targets)
    return losses


def main():
    """Compare every loss trajectory with the stock one, and fail after reporting all."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, default=12)
    # The plans differ from stock training by bfloat16 rounding only: about 2e-4 after 12 steps.
    parser.add_argument("--tolerance", type=float, default=0.005, help="relative, per step")
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.distributed.init_process_group("nccl")
    assert torch.distributed.get_world_size() == 2 * STAGES, "Launch with exactly four GPUs"
    parallel_state.initialize_model_parallel(1, STAGES)
    group = parallel_state.get_data_parallel_group()
    ranks = torch.distributed.get_world_size(group)
    replica = torch.distributed.get_rank(group)
    stage = parallel_state.get_pipeline_model_parallel_rank()

    trees = _trees()
    plans = [_plans(tree, ranks) for tree in trees]
    chosen = [
        [(TREES_PER_STEP * index + offset) % len(trees) for offset in range(TREES_PER_STEP)]
        for index in range(args.steps)
    ]
    targets = [sum(trees[which].target_count for which in step) for step in chosen]

    stock = _build_model(tree_attention=False)
    model = _build_model(tree_attention=True)
    initial = [parameter.detach().clone() for parameter in model.parameters()]

    def flattened(index: int) -> tuple[float, int]:
        # Every replica trains its share of the trajectories of each tree.
        scale = ranks * TREES_PER_STEP / targets[index]
        batches = [
            _flattened_batch(
                trees[which], list(range(replica, len(trees[which].responses), ranks)), scale
            )
            for which in chosen[index]
        ]
        return _schedule(stock, _flattened_forward_step, batches), targets[index]

    reference = _train(stock, initial, args.steps, flattened)
    results = [{"schedule": "megatron", "plan": "stock", "losses": reference}]

    forward_step = TreeReplayForwardStep(group)
    engine = None
    for schedule in ("megatron", "engine"):
        if schedule == "engine":
            # The engine exchanges activations between the stages itself, pass by pass.
            neighbors = PipelineNeighbors(
                parallel_state.get_pipeline_model_parallel_group(),
                previous=None if stage == 0 else stage - 1,
                next=None if stage == STAGES - 1 else stage + 1,
            )
            engine = TreeReplayEngine(model.module, group, neighbors, overlap_passes=True)
        for name in plans[0]:

            def replay(index: int, name=name, schedule=schedule) -> tuple[float, int]:
                step = [(trees[which], plans[which][name]) for which in chosen[index]]
                if schedule == "megatron":
                    scale = TREES_PER_STEP / targets[index]
                    batches = [(tree, plan, scale) for tree, plan in step]
                    return _schedule(model, forward_step, batches), targets[index]
                scale = ranks / targets[index]
                loss = sum(engine.run(tree, plan, loss_scale=scale).loss for tree, plan in step)
                return loss, targets[index]

            losses = _train(model, initial, args.steps, replay)
            results.append(
                {
                    "schedule": schedule,
                    "plan": name,
                    "losses": losses,
                    "worst_relative_difference": max(
                        abs(loss - expected) / expected for loss, expected in zip(losses, reference)
                    ),
                }
            )
            if torch.distributed.get_rank() == 0:
                print(json.dumps(results[-1]), flush=True)

    if torch.distributed.get_rank() == 0:
        print(json.dumps(results[0]), flush=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n")
    torch.distributed.destroy_process_group()
    assert all(torch.isfinite(torch.tensor(result["losses"])).all() for result in results)
    # Each pair of trees is trained on every other step: the stock run has to learn them.
    assert sum(reference[-2:]) < 0.9 * sum(reference[:2]), "Stock training did not lower the loss"
    failed = [
        f"{result['schedule']}/{result['plan']}"
        for result in results[1:]
        if result["worst_relative_difference"] > args.tolerance
    ]
    assert not failed, f"Loss trajectories differ from stock training: {failed}"


if __name__ == "__main__":
    main()
