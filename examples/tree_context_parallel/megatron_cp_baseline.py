# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Step time of Megatron's own context parallelism on the trajectories of replay trees.

The baseline that uses none of the tree code. Every prompt-response pair of a tree is one
sample and one micro-batch, the model is the stock ``GPTModel`` whose attention is Transformer
Engine's context-parallel attention (``context_parallel_size``, ``cp_comm_type``), and
``get_forward_backward_func`` runs the micro-batches of a step through the pipeline stages.
A sample is padded to a multiple of twice the context-parallel size, the number of chunks the
ring splits a sequence into, or to ``--pad-to`` tokens when that is longer; only response
tokens carry loss. A step zeroes the gradients, runs the micro-batches of one tree,
synchronizes the gradients and steps Adam, and is timed like a step of
``replay_benchmark.py``. The records carry the same fields, with strategy ``megatron_cp``.

Launch with ``python -m torch.distributed.run``; the world size must be ``--context-parallel``
times ``--pipeline-stages``.
"""

import argparse
import json
import os
import statistics
import time
from functools import partial
from pathlib import Path

import torch
from replay_benchmark import HEAD_DIM, MODELS, random_tree

from megatron.core import parallel_state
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
from megatron.core.utils import get_batch_on_this_cp_rank


def build_model(arguments: argparse.Namespace) -> GPTModel:
    """One pipeline stage of the named architecture in bfloat16, with stock attention."""
    layers, hidden, heads, kv_heads, feed_forward, vocabulary, rope_base = MODELS[arguments.model]
    stage = parallel_state.get_pipeline_model_parallel_rank()
    stages = parallel_state.get_pipeline_model_parallel_world_size()
    config = TransformerConfig(
        num_layers=layers,
        hidden_size=hidden,
        num_attention_heads=heads,
        num_query_groups=kv_heads,
        kv_channels=HEAD_DIM.get(arguments.model, 128),
        ffn_hidden_size=feed_forward,
        normalization="RMSNorm",
        activation_func=torch.nn.functional.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        add_qkv_bias=arguments.model.startswith("qwen"),
        hidden_dropout=0.0,
        attention_dropout=0.0,
        layernorm_epsilon=1e-6,
        apply_rope_fusion=arguments.rope_fusion,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        pipeline_model_parallel_size=stages,
        context_parallel_size=parallel_state.get_context_parallel_world_size(),
        cp_comm_type=arguments.cp_comm_type,
        # The trajectories of different trees have different lengths.
        variable_seq_lengths=True,
    )
    model = GPTModel(
        config=config,
        transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
        vocab_size=vocabulary,
        max_sequence_length=arguments.max_length,
        pre_process=stage == 0,
        post_process=stage == stages - 1,
        position_embedding_type="rope",
        rotary_base=rope_base,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    return model.cuda().bfloat16()


def flatten(tree: ReplayTree, multiple: int, pad_to: int) -> list[dict[str, torch.Tensor]]:
    """The trajectories of a tree as padded samples ``[1, length]`` on the device.

    A trajectory feeds the prompt and its response without the last token; the response
    tokens are the labels of the last prompt token and of the fed response tokens, weighted
    with the weight of the branch. Padding carries no loss.
    """
    samples = []
    prompt = tree.prompt_length
    for response, weight in zip(tree.responses, tree.weights):
        fed = prompt + response.numel() - 1
        length = -(-max(fed, pad_to) // multiple) * multiple
        tokens = torch.zeros(length, dtype=torch.long)
        tokens[:fed] = torch.cat([tree.prompt, response[:-1]])
        labels = torch.zeros(length, dtype=torch.long)
        labels[prompt - 1 : fed] = response
        loss_mask = torch.zeros(length)
        loss_mask[prompt - 1 : fed] = weight
        samples.append(
            {
                "tokens": tokens[None].cuda(),
                "labels": labels[None].cuda(),
                "loss_mask": loss_mask[None].cuda(),
                "position_ids": torch.arange(length)[None].cuda(),
                "cu_seqlens": None,
            }
        )
    return samples


def forward_step(data_iterator, model: torch.nn.Module, *_):
    """Forward the next sample on this context-parallel rank, as Megatron's training loop does."""
    sample, scale = next(data_iterator)
    batch = get_batch_on_this_cp_rank(
        dict(sample), False, cp_group=parallel_state.get_context_parallel_group()
    )
    output = model(batch["tokens"], batch["position_ids"], None, labels=batch["labels"])
    return output, partial(_loss, loss_mask=batch["loss_mask"], scale=scale)


def _loss(output: torch.Tensor, loss_mask: torch.Tensor, scale: float):
    """This rank's share of the weighted token losses, and what it logs."""
    local = (output.float().view(-1) * loss_mask.view(-1)).sum()
    logged = torch.stack([local.detach().double(), (loss_mask != 0).sum().double()])
    return local * scale, {"lm loss": logged}


class Trainer:
    """One rank of stock Megatron training: model, schedule, gradient synchronization, Adam."""

    def __init__(self, arguments: argparse.Namespace) -> None:
        self.group = parallel_state.get_context_parallel_group()
        self.group_size = torch.distributed.get_world_size(self.group)
        model = build_model(arguments)
        self.vocabulary = MODELS[arguments.model][5]
        self.model = DistributedDataParallel(
            config=model.config,
            ddp_config=DistributedDataParallelConfig(grad_reduce_in_fp32=True),
            module=model,
        )
        self.optimizer = get_megatron_optimizer(
            OptimizerConfig(
                optimizer="adam", lr=arguments.lr, weight_decay=0.0, bf16=True, clip_grad=1.0
            ),
            [self.model],
        )
        self.forward_backward = get_forward_backward_func()
        self.pad_to = arguments.pad_to
        self.world_ranks = torch.distributed.get_world_size()

    def check_replicas(self) -> None:
        """Fail unless every rank of the group holds the same parameters."""
        checksum = sum(float(parameter.double().sum()) for parameter in self.model.parameters())
        bounds = torch.tensor([checksum, -checksum], dtype=torch.float64, device="cuda")
        torch.distributed.all_reduce(bounds, op=torch.distributed.ReduceOp.MAX, group=self.group)
        if bounds[0] != -bounds[1]:
            raise RuntimeError("The replicas of a pipeline stage hold different parameters.")

    def step(self, tree: ReplayTree, samples: list[dict[str, torch.Tensor]]) -> dict[str, float]:
        """One training step on the trajectories of a tree; its measurements over all ranks."""
        # The schedule averages over the micro-batches and the gradient synchronization over
        # the ranks of the group: together the step takes the mean loss of the predicted tokens.
        scale = self.group_size * len(samples) / tree.target_count
        torch.distributed.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter()
        self.model.zero_grad_buffer()
        self.optimizer.zero_grad()
        reports = self.forward_backward(
            forward_step_func=forward_step,
            data_iterator=iter([(sample, scale) for sample in samples]),
            model=[self.model],
            num_microbatches=len(samples),
            seq_length=samples[0]["tokens"].shape[1],
            micro_batch_size=1,
            forward_only=False,
        )
        torch.cuda.synchronize()
        replayed = time.perf_counter()
        finalize_model_grads([self.model])
        self.optimizer.step()
        torch.cuda.synchronize()
        end = time.perf_counter()
        loss = sum(float(report["lm loss"][0]) for report in reports)
        slowest = self._reduce([end - start, replayed - start], torch.distributed.ReduceOp.MAX)
        summed = self._reduce(
            [loss, torch.cuda.max_memory_allocated()], torch.distributed.ReduceOp.SUM
        )
        return {
            "step_seconds": slowest[0],
            "replay_tree_seconds": slowest[1],
            "loss": summed[0] / tree.target_count,
            "mean_peak_memory_bytes": summed[1] / self.world_ranks,
        }

    @staticmethod
    def _reduce(values: list[float], operation) -> list[float]:
        reduced = torch.tensor(values, dtype=torch.float64, device="cuda")
        torch.distributed.all_reduce(reduced, op=operation)
        return reduced.tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(MODELS), default="qwen2.5-7b")
    parser.add_argument("--pipeline-stages", type=int, default=1)
    parser.add_argument("--context-parallel", type=int, required=True)
    parser.add_argument(
        "--cp-comm-type",
        choices=("p2p", "all_gather", "a2a"),
        default="p2p",
        help="how Transformer Engine's attention exchanges key-values: p2p is the ring",
    )
    parser.add_argument(
        "--workloads", type=Path, nargs="+", required=True, help="from build_workloads.py"
    )
    parser.add_argument("--budgets", type=int, nargs="+", required=True)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=4, help="measured steps")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--pad-to", type=int, default=0, help="pad every sample to at least this many tokens"
    )
    parser.add_argument(
        "--pad-to-budget",
        action="store_true",
        help="pad every sample to the budget per trajectory, a fixed --seq-length",
    )
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--max-length", type=int, default=1 << 19)
    parser.add_argument("--rope-fusion", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    torch.distributed.init_process_group("nccl")
    rank = torch.distributed.get_rank()
    parallel_state.initialize_model_parallel(
        1, arguments.pipeline_stages, context_parallel_size=arguments.context_parallel
    )
    if parallel_state.get_data_parallel_world_size() != 1:
        raise ValueError("The world size must be --context-parallel times --pipeline-stages.")
    # The replicas of a stage must start from the same parameters: same seeds on every rank.
    torch.manual_seed(1234)
    model_parallel_cuda_manual_seed(1234)
    trainer = Trainer(arguments)
    trainer.check_replicas()
    multiple = 2 * arguments.context_parallel

    records = []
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
            pad_to = budget // arguments.group_size if arguments.pad_to_budget else arguments.pad_to
            flattened = [flatten(tree, multiple, pad_to) for tree in trees]
            steps = []
            for index in range(arguments.warmup + arguments.steps):
                which = index % len(trees)
                torch.cuda.reset_peak_memory_stats()
                measured = trainer.step(trees[which], flattened[which])
                measured.update(
                    warmup=index < arguments.warmup,
                    prompt_length=trees[which].prompt_length,
                    response_length=trees[which].response_lengths[0],
                    padded_length=flattened[which][0]["tokens"].shape[1],
                )
                steps.append(measured)
            kept = [step for step in steps if not step["warmup"]]
            record = {
                "dataset": workload["dataset"],
                "model": arguments.model,
                "budget": budget,
                "group_size": arguments.group_size,
                "ranks": trainer.world_ranks,
                "pipeline_stages": arguments.pipeline_stages,
                "context_parallel": arguments.context_parallel,
                "cp_comm_type": arguments.cp_comm_type,
                "pad_to": pad_to,
                "schedule": "megatron",
                "trees_per_step": 1,
                "strategy": "megatron_cp",
                "step_seconds": sum(step["step_seconds"] for step in kept) / len(kept),
                "median_step_seconds": statistics.median(step["step_seconds"] for step in kept),
                "replay_tree_seconds": sum(step["replay_tree_seconds"] for step in kept)
                / len(kept),
                "loss": sum(step["loss"] for step in kept) / len(kept),
                "mean_peak_memory_bytes": sum(step["mean_peak_memory_bytes"] for step in kept)
                / len(kept),
                "steps": steps,
            }
            records.append(record)
            if rank == 0:
                print(
                    f"{workload['dataset']} budget={budget} megatron_cp "
                    f"({arguments.cp_comm_type}): step {record['median_step_seconds']:.3f} s, "
                    f"loss {record['loss']:.3f}, samples of "
                    f"{sorted({step['padded_length'] for step in steps})} tokens",
                    flush=True,
                )
                arguments.output.parent.mkdir(parents=True, exist_ok=True)
                arguments.output.write_text(json.dumps({"records": records}, indent=1))
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
