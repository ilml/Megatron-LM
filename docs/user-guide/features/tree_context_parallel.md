{/*
   Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# Tree Context Parallelism for Response Replay

The update stage of RL post-training re-evaluates groups of sampled responses under the
current policy. Every group is a *replay tree*: one prompt shared by `G` response branches.
Ring context parallelism flattens the tree into `G` prompt-response sequences, so the prompt
is recomputed, and its key-values are rotated through the ring, once per branch.

Tree context parallelism executes the tree as a tree. It follows
[AugTree](https://arxiv.org/abs/2609.33133):

- **Prefill once.** One differentiable pass computes the prompt and keeps the prompt
  key-values of every layer. Replay passes feed response tokens only and read the cached
  prompt. Each replay backward leaves its gradient on the cached key-values; one final backward
  carries the sum through the prefill graph, so the gradients are exactly those of the
  flattened sequences.
- **TreeMoveKV.** The ranks form lanes. A lane replays whole branches, and key-values rotate
  only inside the lane. Each lane prefills its own copy of the prompt. Best when responses
  dominate.
- **MoveQ.** Prompt key-values stay on the ranks that computed them. Response queries visit
  the ranks, each rank returns a partial softmax state, and the query owner merges them. Best
  when the prompt dominates, because queries of short responses are much smaller than the
  key-values of a long prompt.
- **Planner.** For every tree an online planner enumerates the degree, the primitive and the
  replay grid (sequential rounds of concurrent lanes), places the branches on the grid and
  picks the fastest candidate that fits in memory, including the fused ring fallback for short
  trees.

## Components

| Component | Location |
| --- | --- |
| Block kernels, primitives (`MoveKVRing`, `MoveQ`, `ExchangeKV`), core attention module | `megatron/core/ops/attention/tree_cp` |
| `ReplayTree`, `ReplayPlan`, `BlockPlan` | `megatron/core/context_parallel/tree/tree.py`, `plan.py` |
| `ReplayPlanner`, `assign_grid`, baseline plans | `megatron/core/context_parallel/tree/planner.py` |
| Block-level placement in the style of dynamic context parallelism | `megatron/core/context_parallel/tree/block_placement.py` |
| `TreeReplayEngine` | `megatron/core/context_parallel/tree/engine.py` |
| `TreeReplayForwardStep`, the forward step for Megatron's forward-backward functions | `megatron/core/context_parallel/tree/schedule.py` |
| Benchmark and workload builder | `examples/tree_context_parallel` |

## How ranks are used

The model is built with `context_parallel_size=1`. The data-parallel replicas of a pipeline
stage form the tree context-parallel group: they hold the same parameters and execute one tree
together. A rank embeds and processes only the tokens the plan gives it, packed into one
sequence of batch size 1; attention is the only operator that communicates. Summing the
parameter gradients over the group, which data-parallel gradient synchronization already
does, gives the gradient of the tree. Tensor parallelism is not supported yet.

With pipeline parallelism every stage runs the same passes. A stage receives the activations
of a pass from the previous stage, sends its output to the next one, and returns the input
gradient during the backward of that pass. By default a pass goes forward and backward through
all stages before the next pass starts, which frees its activations early but leaves the other
stages idle. `TreeReplayEngine(..., overlap_passes=True)` runs the forwards of all passes of a
tree first and the backwards in reverse order, so that consecutive stages work on consecutive
passes at the same time; the activations of all passes are then alive together, and
`ReplayPlanner(..., overlap_passes=True)` accounts for that memory.

`TreeReplayEngine(..., fuse_passes=True)` runs the prefill and the replay of a split plan with
one round as a single pass: a rank feeds its prompt rows and its replay rows to the model
together, and every attention layer prefills the prompt rows and then replays the others
against the prompt key-values of that layer. The tree then goes through the model, and through
the pipeline stages, once instead of twice, which matters when the fixed cost of a pass is
comparable with its token work. Plans with several rounds keep their passes, so that a round
frees its activations before the next one runs. `ReplayPlanner(..., fuse_passes=True)` counts
one pass for such a plan, and `TreeReplayForwardStep(..., fuse_passes=True)` does the same
under Megatron's forward-backward functions. There a stage runs every pass of a tree before it
hands the tree to the next stage, so the fused pass saves a model call per stage and tree;
under the engine's own loop with overlapped passes the stages already work on the prefill and
the replay at the same time, and fusing gains nothing.

`ReplayPlanner(..., block_plans=True)` extends the search beyond the primitives of the paper:
for every degree it also scores a single-pass block plan (`place_blocks`), in which the prompt
is held once and every rank fetches the key-values it reads from the ranks that own them, one
exchange per layer forward and two backward. A ring pays `2 (d - 1) + 1` exchanges per layer
for degree `d`; where the latency of an exchange rather than the bytes it carries bounds the
ring, the block plan is the faster way to run a tree, and the planner then returns a
`BlockPlan`, which the engine runs like any other plan. Its estimate has a calibration factor
of its own (`BLOCK_PLAN_SCALE` in `ClusterProfile.scales`).

## Usage

Swap the core attention of the layer spec and drive the model with the engine:

```python
from megatron.core.context_parallel.tree.engine import TreeReplayEngine
from megatron.core.context_parallel.tree.planner import (
    AttentionShape,
    ClusterProfile,
    ReplayPlanner,
)
from megatron.core.context_parallel.tree.specs import with_tree_attention
from megatron.core.context_parallel.tree.tree import ReplayTree

model = GPTModel(
    config=config,
    transformer_layer_spec=with_tree_attention(get_gpt_layer_with_transformer_engine_spec()),
    vocab_size=vocab_size,
    max_sequence_length=max_sequence_length,
    position_embedding_type="rope",
)
group = parallel_state.get_data_parallel_group()
engine = TreeReplayEngine(model, group)
planner = ReplayPlanner(
    AttentionShape(layers=28, query_heads=28, kv_heads=4, head_dim=128),
    ClusterProfile(),  # measure one; see below
    group_size=torch.distributed.get_world_size(group),
)

tree = ReplayTree(prompt=prompt_ids, responses=response_ids, weights=advantages)
plan = planner.plan(tree.prompt_length, tree.response_lengths).plan
result = engine.run(tree, plan, loss_scale=1.0 / tree.target_count)
# Gradients are on the parameters of every rank: synchronize them and step the optimizer.
```

Every rank of the group must pass the same tree and the same plan. The loss of a tree is the
weighted negative log-likelihood of its response tokens; the weight of a branch is, for
example, its advantage.

### Under Megatron's forward-backward functions

`TreeReplayForwardStep` is a `forward_step_func` for the functions `get_forward_backward_func`
returns, so a training loop keeps its schedule, its gradient synchronization and its
optimizer. A tree is one micro-batch: without pipeline parallelism it is forwarded and
backpropagated at once, with pipeline parallelism the trees go through the stages in the 1F1B
order and the stages exchange activations through Megatron's `P2PCommunicator`.

```python
from megatron.core.context_parallel.tree.schedule import TreeReplayForwardStep
from megatron.core.pipeline_parallel.schedules import get_forward_backward_func

forward_step = TreeReplayForwardStep(parallel_state.get_data_parallel_group())
batches = [(tree, planner.plan(tree.prompt_length, tree.response_lengths).plan) for tree in trees]
losses = get_forward_backward_func()(
    forward_step_func=forward_step,
    data_iterator=iter(batches),
    model=[model],  # GPTModel, or DistributedDataParallel around it
    num_microbatches=len(batches),
    seq_length=1,  # unused: the config sets variable_seq_lengths=True
    micro_batch_size=1,
    forward_only=False,
)
```

The forward step builds all passes of a tree into one graph (`TreeReplayEngine.forward`): the
replay passes read the prefill key-values directly, and the single backward of the schedule
runs the replay passes before the prefill pass in the same order on every rank. A stage sends
the rows of all passes in one tensor, so the model config needs `variable_seq_lengths=True`
under pipeline parallelism. The activations of all passes of a tree are alive until its
backward; plan with `ReplayPlanner(..., overlap_passes=True)`. The loss of a micro-batch is
the mean token loss of its tree (or `loss_scale` times its sum, with `(tree, plan, loss_scale)`
items); a rank backpropagates its share times the group size, so that the mean over the group
taken by `DistributedDataParallel` is the gradient of that loss.

The default `ClusterProfile` holds placeholder costs. `examples/tree_context_parallel/replay_benchmark.py`
measures a profile for a model and a layout (compute per token and per attention pair, kernel
call and exchange overheads, bytes per second, memory per token) and stores it as JSON.

## Benchmark

`examples/tree_context_parallel` holds the scripts that compare execution strategies on
prompt-response corpora:

- `build_workloads.py` tokenizes a corpus into prompt-response pairs and, for every token
  budget `B = G * (prompt + response)` and group size `G`, keeps the pairs whose length is
  closest to `B / G`. For LMSYS-Chat-1M the rule `lmsys` takes every user-assistant turn on
  its own, and `lmsys_history` takes the conversation up to a user message as the prompt of
  the assistant message that follows. `--min-response` skips pairs whose response is too
  short to give every rank of a ring a part of it.
- `replay_benchmark.py` trains on the trees of a workload with one strategy after the other
  and records the step time, the attention and communication time, the prefill and replay
  time, the bytes moved and the plans. `--restart-per-strategy` starts every strategy from
  the same parameters, which makes the loss trajectories comparable.
  `--schedule megatron` runs the trees through Megatron's forward-backward function instead
  of the engine's own pass loop; `mega_n` then is one micro-batch per trajectory in the 1F1B
  order. `--trees-per-step` replays several trees per optimizer step: under Megatron's
  schedule they are the micro-batches of the step, and the pipeline stages work on different
  trees at the same time. `--fuse-passes` runs prefill and a single replay round as one pass.
- `megatron_cp_baseline.py` times Megatron's own context parallelism on the same trees: the
  stock `GPTModel` with Transformer Engine's ring attention (`context_parallel_size`), every
  trajectory a padded sample and a micro-batch of its own under Megatron's forward-backward
  function. It uses none of the tree code and gives the same loss as `mega_n`.
- `planner_benchmark.py` times the planner and block-level placement against the tree size.

| Strategy | Plan |
| --- | --- |
| `mega_n` | Flattened trajectories on a zigzag ring, one trajectory per forward-backward pass (`flattened_ring_plan(ranks, trajectories_per_pass=1)`) |
| `mega_n_batched` | The same with all trajectories of the tree in one pass |
| `mega_r` | Prefill once, then one zigzag ring over all ranks for the responses |
| `dcp` | Block-level placement, key-values fetched from the ranks that own them, one pass |
| `dcp_split` | Prefill once on a zigzag ring, then the response blocks under block-level placement in one replay pass; every rank fetches the cached prompt and the earlier blocks of its branches from their owners (`place_blocks(..., split=True)`) |
| `tree_cp` | The planner's choice among the primitives of the paper |
| `tree_cp_blocks` | The planner's choice when it may also take a single-pass block plan (`ReplayPlanner(..., block_plans=True)`) |
| `tree_cp_n`, `tree_cp_ring`, `tree_cp_moveq` | The planner at full degree restricted to as many lanes as there are branches (one per rank at most), to one ring, or to MoveQ |

## Tests

- `tests/unit_tests/ops/test_tree_cp_attention.py`: block kernels and primitives against dense
  masked attention, outputs and gradients, in float64.
- `tests/unit_tests/context_parallel/test_tree_replay.py`: the planner, and the engine and the
  forward step against flattened training, loss and parameter gradients. Run both under
  `python -m torch.distributed.run --nproc-per-node=<ranks> -m pytest`; the tests adapt to the
  world size, and those that need a second rank or a second pipeline stage skip without one.
- `tests/unit_tests/determinism/kernels/test_tree_cp_block_kernels.py`: bit-exact replay of the
  FlashAttention block kernels.
- `tests/functional_tests/test_cases/gpt/gpt_tree_cp_replay/test_training.py`: four ranks, two
  pipeline stages of two replicas, train a small GPT on trees under seven plans, through
  Megatron's 1F1B function and through the engine's pass loop, and compare every loss
  trajectory with stock Megatron training of the flattened sequences. It needs no dataset and
  no golden values:
  `python -m torch.distributed.run --standalone --nproc-per-node=4 -m tests.functional_tests.test_cases.gpt.gpt_tree_cp_replay.test_training`.

## Limitations

- Causal self-attention without attention dropout, `tensor_model_parallel_size=1`.
- The `flash` kernel backend needs FlashAttention 2 (`flash_attn.flash_attn_interface`); the
  `torch` backend is an eager reference.
- Plans keep every executing rank non-empty in every fused and replay pass; the planner
  lowers the degree for trees that are too short. A prompt with fewer tokens than a prefill
  lane has ranks is prefilled by the first ranks of the lane, one token each; the other ranks
  of the lane join for the replay.
