# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Training-stage benchmark of replay trees under different context-parallel strategies.

Every rank of a pipeline stage is a replica of that stage; the replicas execute one replay
tree together as a tree context-parallel group. A step replays one tree, synchronizes the
gradients over the group and updates the parameters. The benchmark reports the step time, the
attention time, the prefill and replay time, the communication volume and the planner solve
time of each strategy.

Strategies:
  mega_n         flattened prompt-response pairs on a ring, one trajectory per pass (a
                 micro-batch of one sequence), no prompt reuse
  mega_n_batched the same with all trajectories in one pass
  mega_r         prompt prefilled once, all responses on one ring
  dcp            prompt held once, block-level placement, direct key-value exchange, one pass
  dcp_split      prompt prefilled once on a ring, response blocks placed and replayed with
                 direct key-value exchange
  tree_cp        planner-selected plan
  tree_cp_n      TreeMoveKV with as many lanes as there are branches, one per rank at most
  tree_cp_ring   TreeMoveKV with one lane
  tree_cp_moveq  MoveQ
  tree_cp_blocks planner-selected plan when the search may also take a single-pass block plan
                 with direct key-value exchange (the placement of ``dcp``), which is not one
                 of AugTree's primitives

``--schedule engine`` lets the replay engine run the passes of a tree one after the other
and exchange activations between the pipeline stages itself. ``--schedule megatron`` hands
the trees to Megatron's forward-backward function (``get_forward_backward_func``): a tree is
one micro-batch, and ``mega_n`` becomes one micro-batch per trajectory in the 1F1B order.
With ``--trees-per-step`` above 1 the pipeline stages work on different trees at the same time.

Launch with ``python -m torch.distributed.run``; the world size must be a multiple of
``--pipeline-stages``.
"""

import argparse
import dataclasses
import json
import os
import statistics
import time
from pathlib import Path

import torch

from megatron.core import parallel_state
from megatron.core.context_parallel.tree.block_placement import place_blocks
from megatron.core.context_parallel.tree.engine import PipelineNeighbors, TreeReplayEngine
from megatron.core.context_parallel.tree.plan import BlockPlan, ReplayPlan, ReplayPrimitive
from megatron.core.context_parallel.tree.planner import (
    BLOCK_PLAN_SCALE,
    AttentionShape,
    ClusterProfile,
    ReplayPlanner,
    flattened_ring_plan,
    prompt_reuse_ring_plan,
    with_scales,
)
from megatron.core.context_parallel.tree.schedule import TreeReplayForwardStep
from megatron.core.context_parallel.tree.specs import with_tree_attention
from megatron.core.context_parallel.tree.tree import ReplayTree
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.ops.attention.tree_cp.communication import PointToPoint
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig

# layers, hidden size, query heads, key-value heads, feed-forward size, vocabulary, RoPE base
MODELS = {
    "qwen2.5-1.5b": (28, 1536, 12, 2, 8960, 151936, 1000000),
    "qwen2.5-3b": (36, 2048, 16, 2, 11008, 151936, 1000000),
    "qwen2.5-7b": (28, 3584, 28, 4, 18944, 152064, 1000000),
    "qwen2.5-14b": (48, 5120, 40, 8, 13824, 152064, 1000000),
    "llama3.1-8b": (32, 4096, 32, 8, 14336, 128256, 500000),
    "tiny": (4, 256, 8, 2, 1024, 4096, 10000),
}
HEAD_DIM = {"tiny": 32}
STRATEGIES = (
    "mega_n",
    "mega_r",
    "dcp",
    "tree_cp",
    "tree_cp_n",
    "tree_cp_ring",
    "tree_cp_moveq",
    "mega_n_batched",
    "dcp_split",
    "tree_cp_blocks",
)


def build_model(name: str, max_length: int, rope_fusion: bool) -> tuple[GPTModel, AttentionShape]:
    """One pipeline stage of the named architecture in bfloat16, with random parameters."""
    layers, hidden, heads, kv_heads, feed_forward, vocabulary, rope_base = MODELS[name]
    stage = parallel_state.get_pipeline_model_parallel_rank()
    stages = parallel_state.get_pipeline_model_parallel_world_size()
    config = TransformerConfig(
        num_layers=layers,
        hidden_size=hidden,
        num_attention_heads=heads,
        num_query_groups=kv_heads,
        kv_channels=HEAD_DIM.get(name, 128),
        ffn_hidden_size=feed_forward,
        normalization="RMSNorm",
        activation_func=torch.nn.functional.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        add_qkv_bias=name.startswith("qwen"),
        hidden_dropout=0.0,
        attention_dropout=0.0,
        layernorm_epsilon=1e-6,
        apply_rope_fusion=rope_fusion,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        pipeline_model_parallel_size=stages,
        # A stage sends as many rows as the plan of a tree gives its rank.
        variable_seq_lengths=True,
    )
    model = GPTModel(
        config=config,
        transformer_layer_spec=with_tree_attention(get_gpt_layer_with_transformer_engine_spec()),
        vocab_size=vocabulary,
        max_sequence_length=max_length,
        pre_process=stage == 0,
        post_process=stage == stages - 1,
        position_embedding_type="rope",
        rotary_base=rope_base,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    shape = AttentionShape(layers, heads, kv_heads, config.kv_channels)
    return model.cuda().bfloat16(), shape


def random_tree(prompt_length: int, response_lengths: list[int], vocabulary: int, seed: int):
    """A tree with the given token counts; every rank draws the same ids and weights."""
    generator = torch.Generator().manual_seed(seed)
    return ReplayTree(
        prompt=torch.randint(vocabulary, (prompt_length,), generator=generator),
        responses=tuple(
            torch.randint(vocabulary, (length,), generator=generator) for length in response_lengths
        ),
        weights=tuple(torch.rand(len(response_lengths), generator=generator).tolist()),
    )


class Trainer:
    """One rank of the replay trainer: engine, gradient synchronization and optimizer."""

    def __init__(self, arguments: argparse.Namespace) -> None:
        self.group = parallel_state.get_data_parallel_group()
        self.group_size = torch.distributed.get_world_size(self.group)
        stage = parallel_state.get_pipeline_model_parallel_rank()
        stages = parallel_state.get_pipeline_model_parallel_world_size()
        model, self.shape = build_model(
            arguments.model, arguments.max_length, arguments.rope_fusion
        )
        self.vocabulary = MODELS[arguments.model][5]
        self.model = DistributedDataParallel(
            config=model.config,
            ddp_config=DistributedDataParallelConfig(grad_reduce_in_fp32=True),
            module=model,
        )
        self.learning_rate = arguments.lr
        self.optimizer = self._optimizer()
        self.forward_step = None
        if arguments.schedule == "megatron":
            # Every pass of a tree is alive until the tree is backpropagated.
            self.overlap_passes = True
            self.forward_step = TreeReplayForwardStep(self.group, fuse_passes=arguments.fuse_passes)
            self.forward_backward = get_forward_backward_func()
            self.engine = self.forward_step.engine(model)
        else:
            neighbors = None
            if stages > 1:
                neighbors = PipelineNeighbors(
                    parallel_state.get_pipeline_model_parallel_group(),
                    previous=None if stage == 0 else stage - 1,
                    next=None if stage == stages - 1 else stage + 1,
                )
            self.overlap_passes = arguments.overlap_passes
            self.engine = TreeReplayEngine(
                model,
                self.group,
                neighbors,
                overlap_passes=self.overlap_passes,
                fuse_passes=arguments.fuse_passes,
            )
        self.fuse_passes = arguments.fuse_passes
        self.world_ranks = torch.distributed.get_world_size()

    def _optimizer(self):
        return get_megatron_optimizer(
            OptimizerConfig(
                optimizer="adam", lr=self.learning_rate, weight_decay=0.0, bf16=True, clip_grad=1.0
            ),
            [self.model],
        )

    def snapshot(self) -> list[torch.Tensor]:
        """Copies of the parameters, to restart training from the same point."""
        return [parameter.detach().clone() for parameter in self.model.parameters()]

    def restore(self, snapshot: list[torch.Tensor]) -> None:
        """Reset the parameters to a snapshot and the optimizer to its initial state."""
        with torch.no_grad():
            for parameter, saved in zip(self.model.parameters(), snapshot):
                parameter.copy_(saved)
        self.optimizer = self._optimizer()

    def check_replicas(self) -> None:
        """Fail unless every rank of the group holds the same parameters."""
        checksum = sum(float(parameter.double().sum()) for parameter in self.model.parameters())
        bounds = torch.tensor([checksum, -checksum], dtype=torch.float64, device="cuda")
        torch.distributed.all_reduce(bounds, op=torch.distributed.ReduceOp.MAX, group=self.group)
        if bounds[0] != -bounds[1]:
            raise RuntimeError("The replicas of a pipeline stage hold different parameters.")

    def set_timed(self, timed: bool) -> None:
        """Turn attention, communication and phase timing on or off."""
        self.engine.timed = timed
        self.engine.kernels.timed = timed
        self.engine.link.timed = timed

    def reset_counters(self) -> None:
        """Clear every timer and traffic counter."""
        self.engine.kernels.timers.reset()
        self.engine.communication.reset()
        self.engine.phases.reset()

    def run(self, trees: list[tuple[ReplayTree, ReplayPlan | BlockPlan]]) -> float:
        """Forward and backward the trees of a step under the schedule.

        The loss of the step is the mean token loss over its trees. Returns this rank's loss sum.
        """
        targets = sum(tree.target_count for tree, _ in trees)
        if self.forward_step is None:
            scale = self.group_size / targets
            return sum(self.engine.run(tree, plan, loss_scale=scale).loss for tree, plan in trees)
        batches = []
        for tree, plan in trees:
            if isinstance(plan, ReplayPlan) and plan.trajectories_per_pass:
                # Flattened trajectories are micro-batches of their own, as Megatron trains them.
                size = plan.trajectories_per_pass
                whole = dataclasses.replace(plan, trajectories_per_pass=0)
                batches += [
                    (
                        ReplayTree(
                            tree.prompt,
                            tree.responses[first : first + size],
                            tree.weights[first : first + size],
                        ),
                        whole,
                    )
                    for first in range(0, len(tree.responses), size)
                ]
            else:
                batches.append((tree, plan))
        # The schedule averages over the micro-batches.
        scale = len(batches) / targets
        reports = self.forward_backward(
            forward_step_func=self.forward_step,
            data_iterator=iter([(tree, plan, scale) for tree, plan in batches]),
            model=[self.model],
            num_microbatches=len(batches),
            seq_length=1,
            micro_batch_size=1,
            forward_only=False,
        )
        return sum(float(report["lm loss"][0]) for report in reports)

    def replay(self, tree: ReplayTree, plan: ReplayPlan | BlockPlan) -> tuple[float, float]:
        """Forward and backward one tree; returns the wall time and this rank's loss."""
        torch.distributed.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss = self.run([(tree, plan)])
        torch.cuda.synchronize()
        return time.perf_counter() - start, loss

    def step(self, trees: list[tuple[ReplayTree, ReplayPlan | BlockPlan]]) -> dict[str, float]:
        """One training step on trees with their plans; returns its measurements over all ranks."""
        self.reset_counters()
        torch.distributed.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter()
        self.model.zero_grad_buffer()
        self.optimizer.zero_grad()
        loss = self.run(trees)
        torch.cuda.synchronize()
        replayed = time.perf_counter()
        finalize_model_grads([self.model])
        self.optimizer.step()
        torch.cuda.synchronize()
        end = time.perf_counter()
        timers, traffic, phases = (
            self.engine.kernels.timers,
            self.engine.communication,
            self.engine.phases,
        )
        slowest = self._reduce([end - start, replayed - start], torch.distributed.ReduceOp.MAX)
        summed = self._reduce(
            [
                loss,
                timers.forward_seconds,
                timers.backward_seconds,
                traffic.bytes_sent,
                traffic.reduction_bytes_sent,
                traffic.seconds,
                phases.prefill_seconds,
                phases.replay_seconds,
                phases.fused_seconds,
                torch.cuda.max_memory_allocated(),
                traffic.reduction_seconds,
            ],
            torch.distributed.ReduceOp.SUM,
        )
        ranks = self.world_ranks
        return {
            "step_seconds": slowest[0],
            "replay_tree_seconds": slowest[1],
            "loss": summed[0] / sum(tree.target_count for tree, _ in trees),
            "attention_forward_seconds": summed[1] / ranks,
            "attention_backward_seconds": summed[2] / ranks,
            "ring_bytes": summed[3],
            "reduction_bytes": summed[4],
            "communication_seconds": summed[5] / ranks,
            "prefill_seconds": summed[6] / ranks,
            "replay_seconds": summed[7] / ranks,
            "fused_seconds": summed[8] / ranks,
            "mean_peak_memory_bytes": summed[9] / ranks,
            "reduction_seconds": summed[10] / ranks,
        }

    @staticmethod
    def _reduce(values: list[float], operation) -> list[float]:
        reduced = torch.tensor(values, dtype=torch.float64, device="cuda")
        torch.distributed.all_reduce(reduced, op=operation)
        return reduced.tolist()


def calibrate(trainer: Trainer, lengths: list[int], samples: int) -> ClusterProfile:
    """Measure the costs the planner needs on this model, layout and cluster.

    Compute costs come from single-rank passes over one sequence of growing length: their
    time is a constant plus a term per token plus a term per attention pair. The cost of a
    kernel call comes from two trees that differ only in how many calls they need.
    Communication costs come from ring exchanges of growing size. The memory per token is the
    peak allocation of the longest single-rank pass.
    """
    vocabulary = trainer.vocabulary
    solo = flattened_ring_plan(1)

    def best_time(tree: ReplayTree, plan) -> float:
        trainer.replay(tree, plan)
        return min(trainer.replay(tree, plan)[0] for _ in range(samples))

    rows, times = [], []
    baseline = torch.cuda.memory_allocated()
    token_bytes = 0.0
    for length in lengths:
        tree = random_tree(length // 2, [length - length // 2 + 1], vocabulary, seed=length)
        torch.cuda.reset_peak_memory_stats()
        times.append(best_time(tree, solo))
        rows.append([1.0, float(length), length * length / 2])
        token_bytes = (torch.cuda.max_memory_allocated() - baseline) / length
    solution = torch.linalg.lstsq(
        torch.tensor(rows, dtype=torch.float64), torch.tensor(times, dtype=torch.float64)[:, None]
    ).solution[:, 0]
    pass_seconds, token_seconds, pair_seconds = (max(float(value), 0.0) for value in solution)

    # Same tokens and pairs, different numbers of kernel calls: equal against distinct lengths.
    branches, base = 16, 64
    equal = random_tree(256, [base + branches + 1] * branches, vocabulary, seed=1)
    distinct = random_tree(
        256, [base + 2 * branch + 2 for branch in range(branches)], vocabulary, seed=2
    )
    timers = trainer.engine.kernels.timers
    seconds, calls = [], []
    for tree in (equal, distinct):
        seconds.append(best_time(tree, solo))
        timers.reset()
        trainer.replay(tree, solo)
        calls.append(timers.kernel_calls)
    # A rank counts the calls of its own pipeline stage; the time spans all stages.
    stages = parallel_state.get_pipeline_model_parallel_world_size()
    call_seconds = max(seconds[1] - seconds[0], 0.0) / max(stages * (calls[1] - calls[0]), 1)

    link = PointToPoint(trainer.group)
    rank = torch.distributed.get_rank(trainer.group)
    ranks = trainer.group_size
    sizes, seconds = [], []
    if ranks > 1:
        for megabytes in (1, 8, 64, 256):
            payload = torch.zeros(megabytes << 20, dtype=torch.uint8, device="cuda")
            buffer = torch.empty_like(payload)
            elapsed = []
            for _ in range(samples + 1):
                torch.distributed.barrier()
                torch.cuda.synchronize()
                start = time.perf_counter()
                link.exchange([((rank + 1) % ranks, payload)], [((rank - 1) % ranks, buffer)])
                torch.cuda.synchronize()
                elapsed.append(time.perf_counter() - start)
            sizes.append([1.0, float(payload.numel())])
            seconds.append(Trainer._reduce([min(elapsed[1:])], torch.distributed.ReduceOp.MAX)[0])
        solution = torch.linalg.lstsq(
            torch.tensor(sizes, dtype=torch.float64),
            torch.tensor(seconds, dtype=torch.float64)[:, None],
        ).solution[:, 0]
        exchange_seconds, byte_seconds = (max(float(value), 0.0) for value in solution)
    else:
        exchange_seconds = byte_seconds = 0.0

    measured = Trainer._reduce(
        [pass_seconds, token_seconds, pair_seconds, call_seconds, token_bytes],
        torch.distributed.ReduceOp.MAX,
    )
    # Every rank must plan with the same limit: the tightest one.
    memory_bytes = Trainer._reduce(
        [0.85 * torch.cuda.get_device_properties(0).total_memory - baseline],
        torch.distributed.ReduceOp.MIN,
    )[0]
    return ClusterProfile(
        pass_seconds=measured[0],
        token_seconds=measured[1],
        pair_seconds=measured[2],
        call_seconds=measured[3],
        kv_byte_seconds=byte_seconds,
        query_byte_seconds=byte_seconds,
        reduction_byte_seconds=byte_seconds,
        exchange_seconds=exchange_seconds,
        token_bytes=measured[4],
        memory_bytes=memory_bytes,
    )


def calibrate_scales(
    trainer: Trainer, profile: ClusterProfile, samples: int, block_tokens: int
) -> ClusterProfile:
    """Calibration factors from held-out trees: measured over predicted time.

    One factor per primitive, and one for single-pass block plans.
    """
    scales = {}
    ranks = trainer.group_size
    held_out = [(6000, [1500] * 8), (1500, [6000] * 8)]
    for primitive in (*ReplayPrimitive, BLOCK_PLAN_SCALE):
        ratios = []
        for seed, (prompt_length, response_lengths) in enumerate(held_out):
            planner = ReplayPlanner(
                trainer.shape,
                profile,
                ranks,
                degrees=(ranks,),
                primitives=() if primitive == BLOCK_PLAN_SCALE else (primitive,),
                overlap_passes=trainer.overlap_passes,
                fuse_passes=trainer.fuse_passes,
                block_plans=primitive == BLOCK_PLAN_SCALE,
                block_tokens=block_tokens,
            )
            planned = planner.plan(prompt_length, response_lengths)
            tree = random_tree(prompt_length, response_lengths, trainer.vocabulary, seed)
            trainer.replay(tree, planned.plan)
            seconds = min(trainer.replay(tree, planned.plan)[0] for _ in range(samples))
            seconds = Trainer._reduce([seconds], torch.distributed.ReduceOp.MAX)[0]
            ratios.append(seconds / planned.estimate.seconds)
        scales[primitive] = sum(ratios) / len(ratios)
    return with_scales(profile, scales)


def make_plan(strategy: str, trainer: Trainer, profile: ClusterProfile, tree: ReplayTree, blocks):
    """The plan of a strategy for a tree, the solve time and the planner's estimate, if any."""
    ranks = trainer.group_size
    replay = tree.replay_lengths
    estimate = None
    start = time.perf_counter()
    if strategy == "mega_n":
        plan = flattened_ring_plan(ranks, trajectories_per_pass=1)
    elif strategy == "mega_n_batched":
        plan = flattened_ring_plan(ranks)
    elif strategy == "mega_r":
        plan = prompt_reuse_ring_plan(ranks, replay)
    elif strategy in ("dcp", "dcp_split"):
        plan = place_blocks(
            tree.prompt_length,
            replay,
            ranks,
            block_tokens=blocks,
            token_work=profile.token_seconds,
            pair_work=profile.pair_seconds,
            split=strategy == "dcp_split",
        )
    else:
        # As many lanes as the branches allow: every rank its own lane when there are enough.
        branches = max(sum(length > 0 for length in replay), 1)
        most_lanes = max(
            lanes for lanes in range(1, ranks + 1) if ranks % lanes == 0 and lanes <= branches
        )
        options = {
            "tree_cp": {},
            "tree_cp_n": {
                "degrees": (ranks,),
                "primitives": (ReplayPrimitive.TREE_MOVE_KV,),
                "lanes": (most_lanes,),
            },
            "tree_cp_ring": {
                "degrees": (ranks,),
                "primitives": (ReplayPrimitive.TREE_MOVE_KV,),
                "lanes": (1,),
            },
            "tree_cp_moveq": {"degrees": (ranks,), "primitives": (ReplayPrimitive.MOVE_Q,)},
            "tree_cp_blocks": {"block_plans": True, "block_tokens": blocks},
        }[strategy]
        planned = ReplayPlanner(
            trainer.shape,
            profile,
            ranks,
            overlap_passes=trainer.overlap_passes,
            fuse_passes=trainer.fuse_passes,
            **options,
        ).plan(tree.prompt_length, tree.response_lengths)
        plan, estimate = planned.plan, planned.estimate.seconds
    return plan, time.perf_counter() - start, estimate


def _mean(rows: list[dict], key: str) -> float:
    return sum(row[key] for row in rows) / len(rows)


def describe(plan: ReplayPlan | BlockPlan) -> str:
    """Short label of a plan."""
    if isinstance(plan, BlockPlan):
        return f"{'split_' if plan.split else ''}blocks(d={plan.degree})"
    label = f"{plan.primitive.value}(d={plan.degree},b={plan.rounds},s={plan.lanes})"
    if plan.trajectories_per_pass:
        label += f"/{plan.trajectories_per_pass} per pass"
    return label


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(MODELS), default="qwen2.5-7b")
    parser.add_argument("--pipeline-stages", type=int, default=1)
    parser.add_argument(
        "--workloads", type=Path, nargs="+", required=True, help="from build_workloads.py"
    )
    parser.add_argument("--budgets", type=int, nargs="+", required=True)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=STRATEGIES[:4])
    parser.add_argument("--steps", type=int, default=4, help="measured steps per strategy")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--breakdown-steps", type=int, default=2, help="extra timed steps")
    parser.add_argument(
        "--restart-per-strategy",
        action="store_true",
        help="start every strategy from the same parameters, to compare loss trajectories",
    )
    parser.add_argument(
        "--overlap-passes",
        action="store_true",
        help="run all forwards of a tree before its backwards, so that pipeline stages overlap",
    )
    parser.add_argument(
        "--fuse-passes",
        action="store_true",
        help="run the prefill and a single replay round of a tree as one pass through the model",
    )
    parser.add_argument(
        "--schedule",
        choices=("engine", "megatron"),
        default="engine",
        help="who runs the passes: the replay engine, or Megatron's forward-backward function",
    )
    parser.add_argument(
        "--trees-per-step",
        type=int,
        default=1,
        help="trees replayed per optimizer step; the micro-batches of --schedule megatron",
    )
    parser.add_argument("--block-tokens", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--max-length", type=int, default=1 << 19)
    parser.add_argument("--rope-fusion", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--profile", type=Path, help="reuse or store the calibrated profile")
    parser.add_argument(
        "--calibration-lengths", type=int, nargs="+", default=[1024, 2048, 4096, 8192]
    )
    parser.add_argument("--calibration-samples", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    torch.distributed.init_process_group("nccl")
    rank = torch.distributed.get_rank()
    parallel_state.initialize_model_parallel(1, arguments.pipeline_stages)
    # The replicas of a stage must start from the same parameters: same seeds on every rank.
    torch.manual_seed(1234)
    model_parallel_cuda_manual_seed(1234)
    trainer = Trainer(arguments)
    trainer.check_replicas()
    # One step on a small tree allocates the optimizer state before memory is measured.
    trainer.step([(random_tree(64, [9, 9], trainer.vocabulary, seed=0), flattened_ring_plan(1))])

    if arguments.profile is not None and arguments.profile.exists():
        profile = ClusterProfile(**json.loads(arguments.profile.read_text()))
    else:
        profile = calibrate(trainer, arguments.calibration_lengths, arguments.calibration_samples)
        profile = calibrate_scales(
            trainer, profile, arguments.calibration_samples, arguments.block_tokens
        )
        if rank == 0 and arguments.profile is not None:
            arguments.profile.parent.mkdir(parents=True, exist_ok=True)
            arguments.profile.write_text(json.dumps(dataclasses.asdict(profile), indent=1))
    if rank == 0:
        print(f"profile: {profile}", flush=True)

    records = []
    initial = trainer.snapshot() if arguments.restart_per_strategy else None
    for path in arguments.workloads:
        workload = json.loads(path.read_text())
        for budget in arguments.budgets:
            trees = [
                random_tree(
                    entry["prompt_length"], entry["response_lengths"], trainer.vocabulary, seed
                )
                for seed, entry in enumerate(workload["trees"])
                if entry["budget"] == budget and entry["group_size"] == arguments.group_size
            ]
            if not trees:
                raise ValueError(f"The workload has no tree for budget {budget}.")
            for strategy in arguments.strategies:
                if initial is not None:
                    trainer.restore(initial)
                plans = [
                    make_plan(strategy, trainer, profile, tree, arguments.block_tokens)
                    for tree in trees
                ]
                steps = []
                total = arguments.warmup + arguments.steps + arguments.breakdown_steps
                for index in range(total):
                    timed = index >= arguments.warmup + arguments.steps
                    trainer.set_timed(timed)
                    # The trees of a step; the plan and lengths recorded are those of the first.
                    chosen = [
                        (index * arguments.trees_per_step + offset) % len(trees)
                        for offset in range(arguments.trees_per_step)
                    ]
                    tree, (plan, _, _) = trees[chosen[0]], plans[chosen[0]]
                    estimates = [plans[which][2] for which in chosen]
                    torch.cuda.reset_peak_memory_stats()
                    measured = trainer.step([(trees[which], plans[which][0]) for which in chosen])
                    measured.update(
                        timed=timed,
                        warmup=index < arguments.warmup,
                        plan=describe(plan),
                        solve_seconds=sum(plans[which][1] for which in chosen),
                        estimated_replay_seconds=(
                            None if None in estimates else sum(estimates)  # only planner plans
                        ),
                        prompt_length=tree.prompt_length,
                        response_length=tree.response_lengths[0],
                    )
                    steps.append(measured)
                kept = [step for step in steps if not step["warmup"] and not step["timed"]]
                timed_steps = [step for step in steps if step["timed"]] or kept
                record = {
                    "dataset": workload["dataset"],
                    "model": arguments.model,
                    "budget": budget,
                    "group_size": arguments.group_size,
                    "ranks": trainer.world_ranks,
                    "pipeline_stages": arguments.pipeline_stages,
                    "overlap_passes": arguments.overlap_passes,
                    "fuse_passes": arguments.fuse_passes,
                    "schedule": arguments.schedule,
                    "trees_per_step": arguments.trees_per_step,
                    "strategy": strategy,
                    "plans": sorted({step["plan"] for step in steps}),
                    "step_seconds": _mean(kept, "step_seconds"),
                    "median_step_seconds": statistics.median(step["step_seconds"] for step in kept),
                    "replay_tree_seconds": _mean(kept, "replay_tree_seconds"),
                    "solve_seconds": _mean(steps, "solve_seconds"),
                    "ring_bytes": _mean(kept, "ring_bytes"),
                    "reduction_bytes": _mean(kept, "reduction_bytes"),
                    "loss": _mean(kept, "loss"),
                    "mean_peak_memory_bytes": _mean(kept, "mean_peak_memory_bytes"),
                    "steps": steps,
                }
                for key in (
                    "attention_forward_seconds",
                    "attention_backward_seconds",
                    "communication_seconds",
                    "reduction_seconds",
                    "prefill_seconds",
                    "replay_seconds",
                    "fused_seconds",
                ):
                    record[key] = _mean(timed_steps, key)
                records.append(record)
                if rank == 0:
                    print(
                        f"{workload['dataset']} budget={budget} {strategy}: "
                        f"step {record['step_seconds']:.3f} s, plans {record['plans']}, "
                        f"attention {record['attention_forward_seconds']:.3f}"
                        f"+{record['attention_backward_seconds']:.3f} s, "
                        f"ring {record['ring_bytes'] / 2**30:.2f} GiB",
                        flush=True,
                    )
                    arguments.output.parent.mkdir(parents=True, exist_ok=True)
                    arguments.output.write_text(
                        json.dumps(
                            {"profile": dataclasses.asdict(profile), "records": records}, indent=1
                        )
                    )
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
