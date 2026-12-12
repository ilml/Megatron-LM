# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Tree context-parallel attention for replaying prompt-response groups.

A replay tree is one shared prompt followed by independent response branches. A response
token attends to the whole prompt and to its own branch prefix, never to a sibling branch.
The operations in this family evaluate that attention when the tokens of one tree are spread
over the ranks of a context-parallel group. They follow AugTree (arXiv:2609.33133).

Tensor layouts
    Every rank holds its tokens *packed*: the rows of all its segments, one after another.
    A segment is a run of consecutive tokens of one sequence. Packed queries are
    ``[tokens, query_heads, head_dim]`` and packed keys and values are
    ``[tokens, kv_heads, head_dim]``, where ``query_heads`` is a multiple of ``kv_heads``
    (MHA, GQA, MQA). The module accepts Megatron's ``[tokens, 1, heads, head_dim]`` layout.

Block kernels
    A block kernel evaluates a batch of query blocks against a batch of key-value blocks and
    returns the normalized output together with the log-sum-exp of the scores. The pair is a
    partial online-softmax state: partial states of one query over disjoint key-value blocks
    merge exactly (``reference.merge_partial_states``). The backward kernel takes the *merged*
    output and log-sum-exp, so every block contributes its exact share of the gradient.
    ``backends.select_block_attention`` returns the pair of callables an operation binds.

Masks
    Visibility is decided per pair of segments, never per token: a key-value segment is fully
    visible to a later segment of the same sequence, causally visible to itself, and invisible
    otherwise. Prompt key-values cached from a prefill pass are fully visible to every query.

Operations
    ``MoveKVRing`` keeps queries in place and rotates key-value bundles around a lane of
    ranks (ring context parallelism, TreeMoveKV). ``MoveQ`` keeps key-values in place,
    rotates queries around the group and reduces the partial states on the query owner.
    ``ExchangeKV`` sends each rank exactly the key-value rows it reads. All three return the
    same output and the same gradients for the same token ownership.

Process groups
    Communication uses point-to-point operations on the one ``torch.distributed`` group the
    caller supplies. No global parallel state is read.
"""
