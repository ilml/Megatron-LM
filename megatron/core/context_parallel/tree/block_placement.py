# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Block-level placement of a replay tree, in the style of dynamic context parallelism.

The tree is cut into token blocks. A block depends on the blocks it reads: the prompt blocks
before it and the earlier blocks of its own branch. Blocks are placed one by one on the rank
where they add the least key-value traffic, under a cap on the work of every rank. This is a
streaming stand-in for the hypergraph partitioning of DCP (SOSP 2025): the same objective,
balanced work and few cut dependencies, without the tree-specific choices of the replay
planner (prefill once per lane, replay rounds, moving queries).
"""

from __future__ import annotations

from typing import Sequence

from megatron.core.context_parallel.tree.plan import BlockPlan
from megatron.core.ops.attention.tree_cp.layout import PROMPT_SEQUENCE, Segment


def place_blocks(
    prompt_length: int,
    replay_lengths: Sequence[int],
    degree: int,
    block_tokens: int = 512,
    token_work: float = 1.0,
    pair_work: float = 1.0e-4,
    imbalance: float = 0.05,
    split: bool = False,
) -> BlockPlan:
    """Place the token blocks of a tree on up to ``degree`` ranks.

    Args:
        prompt_length: Number of prompt tokens.
        replay_lengths: Number of replay tokens of each branch.
        degree: Number of ranks available.
        block_tokens: Largest number of tokens in a block.
        token_work: Work of a token outside attention.
        pair_work: Work of a token per key-value token it reads.
        imbalance: Fraction by which the work of a rank may exceed the mean.
        split: Whether to place the response blocks only, for replay after a prompt prefill.
            A rank then pays for the prompt key-values with its first response block.

    Returns:
        A plan over the ranks that received tokens.
    """

    def blocks_of(sequence: int, start: int, length: int) -> list[Segment]:
        return [
            Segment(sequence, first, min(block_tokens, start + length - first))
            for first in range(start, start + length, block_tokens)
        ]

    def work(block: Segment) -> float:
        return block.length * (token_work + pair_work * (block.start + block.length / 2))

    prompt_blocks = blocks_of(PROMPT_SEQUENCE, 0, prompt_length)
    branch_blocks = [
        blocks_of(branch, prompt_length, length) for branch, length in enumerate(replay_lengths)
    ]
    # Heavy branches first: they are the hardest to fit under the cap.
    branch_blocks.sort(key=lambda blocks: -sum(work(block) for block in blocks))
    order = [block for blocks in branch_blocks for block in blocks]
    if not split:
        order = prompt_blocks + order
    if not order:
        raise ValueError("The tree has no token to place.")
    cap = (1 + imbalance) * sum(work(block) for block in order) / degree

    loads = [0.0] * degree
    owned: list[list[Segment]] = [[] for _ in range(degree)]
    # Position up to which a rank already reads a sequence: everything before the last block
    # it holds of that sequence. A rank that holds a response block reads the whole prompt.
    reads_until: list[dict[int, int]] = [{} for _ in range(degree)]

    def traffic(block: Segment, rank: int) -> int:
        """Key-value tokens the rank would newly receive if it held the block."""
        seen = reads_until[rank]
        if block.sequence == PROMPT_SEQUENCE:
            return block.start - seen.get(PROMPT_SEQUENCE, 0)
        prompt = prompt_length - seen.get(PROMPT_SEQUENCE, 0)
        return prompt + block.start - seen.get(block.sequence, prompt_length)

    for block in order:
        load = work(block)
        fitting = [rank for rank in range(degree) if loads[rank] + load <= cap]
        if fitting:
            rank = min(fitting, key=lambda rank: (traffic(block, rank), loads[rank]))
        else:
            rank = min(range(degree), key=lambda rank: loads[rank])
        loads[rank] += load
        owned[rank].append(block)
        reads_until[rank][block.sequence] = block.stop
        if block.sequence != PROMPT_SEQUENCE:
            reads_until[rank][PROMPT_SEQUENCE] = prompt_length

    ownership = []
    for blocks in owned:
        blocks.sort(key=lambda block: (block.sequence, block.start))
        segments: list[Segment] = []
        for block in blocks:
            last = segments[-1] if segments else None
            if last is not None and last.sequence == block.sequence and last.stop == block.start:
                segments[-1] = Segment(last.sequence, last.start, last.length + block.length)
            else:
                segments.append(block)
        if segments:
            ownership.append(tuple(segments))
    return BlockPlan(tuple(ownership), split)
