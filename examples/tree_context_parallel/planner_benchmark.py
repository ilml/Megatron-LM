# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Solve time of the replay planner and of block-level placement against the tree size.

A tree of ``G`` branches is sized in attention blocks: ``blocks * block_tokens`` tokens over
the flattened trajectories. For every size and prompt-response ratio the script times

  * ``ReplayPlanner.plan``, which searches every candidate degree, primitive and grid, and
  * ``place_blocks``, run once per candidate degree, as a block-level planner has to.

Runs on a CPU; no process group is needed.
"""

import argparse
import dataclasses
import json
import statistics
import time
from pathlib import Path

from megatron.core.context_parallel.tree.block_placement import place_blocks
from megatron.core.context_parallel.tree.planner import (
    AttentionShape,
    ClusterProfile,
    ReplayPlanner,
)


def _median_seconds(function, repeats: int) -> float:
    function()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--blocks", type=int, nargs="+", default=[2**n for n in range(4, 14)])
    parser.add_argument("--block-tokens", type=int, default=512)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-degree", type=int, default=128)
    parser.add_argument(
        "--ratios", type=float, nargs="+", default=[32.0, 1.0, 1 / 32], help="prompt / response"
    )
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--profile", type=Path, help="calibrated profile from the benchmark")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    profile = ClusterProfile()
    if arguments.profile is not None:
        profile = ClusterProfile(**json.loads(arguments.profile.read_text()))
    # The solve time must not depend on what fits on one machine.
    profile = dataclasses.replace(profile, memory_bytes=float("inf"))
    shape = AttentionShape(layers=28, query_heads=28, kv_heads=4, head_dim=128)

    records = []
    for blocks in arguments.blocks:
        per_branch = blocks * arguments.block_tokens // arguments.group_size
        ranks = min(arguments.max_degree, blocks)
        degrees = [2**power for power in range(ranks.bit_length()) if 2**power <= ranks]
        for ratio in arguments.ratios:
            response = min(max(round(per_branch / (1 + ratio)), 2), per_branch - 1)
            prompt = per_branch - response
            responses = [response] * arguments.group_size
            replay = [response - 1] * arguments.group_size
            planner = ReplayPlanner(shape, profile, ranks, degrees=degrees)
            planned = planner.plan(prompt, responses)

            def place_every_degree(prompt=prompt, replay=replay, degrees=degrees):
                for degree in degrees:
                    place_blocks(prompt, replay, degree, block_tokens=arguments.block_tokens)

            record = {
                "blocks": blocks,
                "ratio": ratio,
                "prompt_length": prompt,
                "response_length": response,
                "degrees": degrees,
                "planner_seconds": _median_seconds(
                    lambda planner=planner, prompt=prompt, responses=responses: planner.plan(
                        prompt, responses
                    ),
                    arguments.repeats,
                ),
                "planner_candidates": planned.candidates,
                "plan": f"{planned.plan.primitive.value}(d={planned.plan.degree},"
                f"b={planned.plan.rounds},s={planned.plan.lanes})",
                "block_placement_seconds": _median_seconds(
                    place_every_degree, max(arguments.repeats // 4, 1)
                ),
            }
            records.append(record)
            print(
                f"blocks={blocks} ratio={ratio:g}: planner "
                f"{1e3 * record['planner_seconds']:.3f} ms over {planned.candidates} candidates "
                f"-> {record['plan']}; block placement "
                f"{1e3 * record['block_placement_seconds']:.3f} ms",
                flush=True,
            )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(records, indent=1))


if __name__ == "__main__":
    main()
