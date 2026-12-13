# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Core attention module that executes a tree context-parallel pass."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from megatron.core.ops.attention.tree_cp.backends import select_block_attention
from megatron.core.ops.attention.tree_cp.primitives import BlockKernels, TreeAttentionOperation
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig


@dataclass
class PromptKeyValueCache:
    """Per-layer prompt key-values of one rank, kept between prefill and replay.

    The prefill pass records the key-values each layer computed. Replay reads detached leaves
    of them, so every replay backward accumulates its gradient on the leaves, and one final
    backward through the recorded tensors carries the sum into the prefill graph. An attached
    cache hands replay the recorded tensors themselves: prefill and replay then form one
    graph, for a single backward over all passes of a tree.
    """

    attached: bool = False
    """Whether replay reads the recorded tensors instead of detached leaves."""

    keys: dict[int, Tensor] = field(default_factory=dict)
    values: dict[int, Tensor] = field(default_factory=dict)
    key_leaves: dict[int, Tensor] = field(default_factory=dict)
    value_leaves: dict[int, Tensor] = field(default_factory=dict)

    def record(self, layer_number: int, key: Tensor, value: Tensor) -> None:
        """Keep the key-values of a layer and create the leaves replay will read."""
        self.keys[layer_number] = key
        self.values[layer_number] = value
        if self.attached:
            self.key_leaves[layer_number], self.value_leaves[layer_number] = key, value
            return
        self.key_leaves[layer_number] = key.detach().requires_grad_(key.requires_grad)
        self.value_leaves[layer_number] = value.detach().requires_grad_(value.requires_grad)

    def leaves(self, layer_number: int) -> tuple[Tensor | None, Tensor | None]:
        """The leaves a layer reads during replay; ``None`` on a rank that prefilled nothing."""
        return self.key_leaves.get(layer_number), self.value_leaves.get(layer_number)

    def gradient_seeds(self) -> tuple[list[Tensor], list[Tensor]]:
        """Recorded tensors and the gradients replay accumulated on their leaves."""
        tensors: list[Tensor] = []
        gradients: list[Tensor] = []
        for layer_number, key in self.keys.items():
            for tensor, leaf in (
                (key, self.key_leaves[layer_number]),
                (self.values[layer_number], self.value_leaves[layer_number]),
            ):
                if leaf.grad is not None:
                    tensors.append(tensor)
                    gradients.append(leaf.grad)
        return tensors, gradients


@dataclass
class TreePass:
    """What the attention layers of one rank execute during one pass."""

    operation: TreeAttentionOperation | None
    """Primitive built for this pass and rank; ``None`` for a pass made of ``parts``."""

    read_cache: PromptKeyValueCache | None = None
    """Prompt cache the layers read; set during replay."""

    record_cache: PromptKeyValueCache | None = None
    """Prompt cache the layers fill; set during prefill."""

    parts: tuple[tuple[int, TreePass], ...] = ()
    """Passes fused into one model call: the number of rows of each, in row order. Every
    layer runs the primitives of the parts one after the other on their rows, so a replay
    part reads the prompt key-values its prefill part recorded in the same layer."""


@dataclass
class TreeAttentionState:
    """Binding between an execution engine and the attention layers of one model."""

    current: TreePass | None = None
    """The pass being executed, or ``None`` for an ordinary local forward."""


class _TreeAttentionFunction(torch.autograd.Function):
    """Autograd node of one layer's tree attention on one rank."""

    @staticmethod
    def forward(ctx, operation, query, key, value, prompt_key, prompt_value):
        """Run the primitive and keep what its backward needs."""
        output, log_sum_exp = operation.forward(query, key, value, prompt_key, prompt_value)
        ctx.operation = operation
        ctx.save_for_backward(query, key, value, prompt_key, prompt_value, output, log_sum_exp)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """Gradients of the local queries, key-values and cached prompt key-values."""
        query, key, value, prompt_key, prompt_value, output, log_sum_exp = ctx.saved_tensors
        gradients = ctx.operation.backward(
            grad_output, query, key, value, prompt_key, prompt_value, output, log_sum_exp
        )
        return (None, *gradients)


class TreeContextParallelAttention(MegatronModule):
    """Core attention whose key-value context is a prompt-response tree across ranks.

    The module is a drop-in ``core_attention``. Without a bound pass it is ordinary causal
    attention over the local sequence. During a pass, an execution engine binds a
    :class:`TreePass` through :attr:`state` and the module hands the packed queries and
    key-values to the pass's primitive.

    Args:
        config: Transformer configuration.
        layer_number: One-based layer number; keys the prompt cache.
        attn_mask_type: Must be causal.
        attention_type: Must be ``"self"``.
        cp_comm_type: Unused; the pass decides how ranks communicate.
        softmax_scale: Score scale; defaults to ``1 / sqrt(head_dim)``.
        pg_collection: Unused; the engine supplies the process group of each pass.
        kernel_backend: Block kernels to bind: ``"flash"`` (FlashAttention 2) or ``"torch"``.
    """

    def __init__(
        self,
        config: TransformerConfig,
        layer_number: int,
        attn_mask_type: AttnMaskType,
        attention_type: str,
        cp_comm_type: str | None = None,
        softmax_scale: float | None = None,
        pg_collection: ProcessGroupCollection | None = None,
        kernel_backend: str = "flash",
    ) -> None:
        super().__init__(config=config)
        if attention_type != "self" or attn_mask_type != AttnMaskType.causal:
            raise ValueError("Tree context-parallel attention is causal self-attention.")
        if config.attention_dropout != 0.0:
            raise ValueError("Tree context-parallel attention does not support attention dropout.")
        if config.tensor_model_parallel_size != 1:
            raise ValueError("Tree context-parallel attention does not support tensor parallelism.")
        self.layer_number = layer_number
        head_dim = config.kv_channels
        self.softmax_scale = softmax_scale if softmax_scale is not None else head_dim**-0.5
        forward_kernel, backward_kernel = select_block_attention(
            kernel_backend, deterministic=config.deterministic_mode
        )
        self.kernels = BlockKernels(forward_kernel, backward_kernel, self.softmax_scale)
        self.state: TreeAttentionState | None = None

    def bind(self, state: TreeAttentionState | None) -> None:
        """Attach or detach the engine state this layer follows."""
        self.state = state

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor | None,
        attn_mask_type: AttnMaskType | None = None,
        attention_bias: Tensor | None = None,
        packed_seq_params: PackedSeqParams | None = None,
    ) -> Tensor:
        """Attend ``[tokens, batch, heads, dim]`` queries; returns ``[tokens, batch, hidden]``."""
        if attention_bias is not None or packed_seq_params is not None:
            raise ValueError(
                "Tree context-parallel attention takes neither an attention bias nor packed "
                "sequence parameters."
            )
        current = self.state.current if self.state is not None else None
        if current is None:
            return self._local_attention(query, key, value)
        if query.shape[1] != 1:
            raise ValueError("A tree context-parallel pass packs its tokens into batch size 1.")
        query, key, value = query[:, 0], key[:, 0], value[:, 0]
        if not current.parts:
            output = self._attend(current, query, key, value)
            return output.reshape(output.shape[0], 1, -1)
        outputs = []
        first = 0
        for rows, part in current.parts:
            last = first + rows
            outputs.append(
                self._attend(part, query[first:last], key[first:last], value[first:last])
            )
            first = last
        if first != query.shape[0]:
            raise ValueError("The parts of a fused pass do not cover its rows.")
        # The backward runs the parts in reverse on every rank: autograd executes the node
        # created last first, so a replay part leaves its gradient on the prompt key-values
        # before the prefill part of the layer is differentiated.
        output = torch.cat(outputs)
        return output.reshape(output.shape[0], 1, -1)

    def _attend(self, tree_pass: TreePass, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        """Run the primitive of one pass on its rows ``[tokens, heads, dim]``."""
        prompt_key = prompt_value = None
        if tree_pass.record_cache is not None:
            tree_pass.record_cache.record(self.layer_number, key, value)
        if tree_pass.read_cache is not None:
            prompt_key, prompt_value = tree_pass.read_cache.leaves(self.layer_number)
        return _TreeAttentionFunction.apply(
            tree_pass.operation, query, key, value, prompt_key, prompt_value
        )

    def _local_attention(self, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        """Causal attention over the local sequence with PyTorch's kernel."""
        tokens, batch = query.shape[:2]
        group = query.shape[2] // key.shape[2]
        key = key.repeat_interleave(group, dim=2)
        value = value.repeat_interleave(group, dim=2)
        output = torch.nn.functional.scaled_dot_product_attention(
            query.permute(1, 2, 0, 3),
            key.permute(1, 2, 0, 3),
            value.permute(1, 2, 0, 3),
            is_causal=True,
            scale=self.softmax_scale,
        )
        return output.permute(2, 0, 1, 3).reshape(tokens, batch, -1)
