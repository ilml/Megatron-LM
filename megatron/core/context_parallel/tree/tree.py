# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The replay tree: one prompt and the responses sampled from it."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True, eq=False)
class ReplayTree:
    """One prompt-response group of a post-training update.

    Trajectory ``i`` is the prompt followed by response ``i``. Its loss is the weighted
    negative log-likelihood of the response tokens: the first response token is predicted
    from the last prompt token and each later one from its predecessor. Replay therefore
    feeds every response without its last token.
    """

    prompt: Tensor
    """Prompt token ids ``[prompt_length]``."""

    responses: tuple[Tensor, ...]
    """Response token ids, one ``[response_length]`` tensor of at least one token per branch."""

    weights: tuple[float, ...]
    """Loss weight of each branch, for example its advantage."""

    def __post_init__(self) -> None:
        if self.prompt.numel() == 0:
            raise ValueError("A replay tree needs a non-empty prompt.")
        if not self.responses or any(response.numel() == 0 for response in self.responses):
            raise ValueError("A replay tree needs at least one response, none of them empty.")
        if len(self.weights) != len(self.responses):
            raise ValueError("A replay tree needs one weight per response.")

    @property
    def prompt_length(self) -> int:
        """Number of prompt tokens."""
        return self.prompt.numel()

    @property
    def response_lengths(self) -> tuple[int, ...]:
        """Number of tokens of each response."""
        return tuple(response.numel() for response in self.responses)

    @property
    def replay_lengths(self) -> tuple[int, ...]:
        """Number of tokens each branch feeds during replay: its response without the last."""
        return tuple(response.numel() - 1 for response in self.responses)

    @property
    def target_count(self) -> int:
        """Number of predicted tokens: every response token."""
        return sum(self.response_lengths)

    @property
    def token_count(self) -> int:
        """Tokens of all trajectories when each one carries its own copy of the prompt."""
        return len(self.responses) * self.prompt_length + sum(self.response_lengths)
