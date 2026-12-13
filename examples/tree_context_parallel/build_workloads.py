# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Build replay workloads from prompt-response corpora.

Every corpus is converted to prompt-response pairs by a fixed rule, the pairs are tokenized,
and for every group size ``G`` and token budget ``B`` the pairs are ranked by
``|log(B / (G * (prompt + response)))|`` with ties broken by corpus order. The best pairs
become replay trees of ``G`` branches. The output holds token counts only; the benchmark
fills trees with random token ids, which does not change the work of a training step.

Corpus files (download them first):
  longreward    sft.jsonl of LongReward-10k: the context followed by the query is the
                prompt, the answer the response.
  longalign     long.jsonl of LongAlign-10k: user message and assistant message.
  lmsys         parquet files of LMSYS-Chat-1M: every user-assistant turn is one pair.
  lmsys_history the same files: every assistant message is a response, and the conversation
                up to and including the user message before it is its prompt.
  wildchat      parquet files of WildChat-1M, by the same rule as lmsys.
  openthoughts  parquet files of OpenThoughts-114k: the problem and the reasoning trace.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Iterator

from tokenizers import Tokenizer


def _message_pairs(
    messages: list[dict], role_key: str, text_key: str, history: bool = False
) -> Iterator[tuple[str, str]]:
    """Consecutive (user, assistant) messages of a conversation.

    With ``history`` the prompt is the conversation up to and including the user message.
    """
    for index, (first, second) in enumerate(zip(messages, messages[1:])):
        if first[role_key] in ("user", "human") and second[role_key] in ("assistant", "gpt"):
            prompt = first[text_key]
            if history:
                prompt = "\n\n".join(message[text_key] for message in messages[: index + 1])
            yield prompt, second[text_key]


def _jsonl_pairs(path: Path) -> Iterator[tuple[str, str]]:
    with path.open() as lines:
        for line in lines:
            row = json.loads(line)
            if "messages" in row:
                yield from _message_pairs(row["messages"], "role", "content")
            else:
                yield f"{row['context']}\n\n{row['query']}", row["answer"]


def _parquet_pairs(path: Path, column: str, role_key: str, text_key: str, history: bool = False):
    import pyarrow.parquet as parquet

    for batch in parquet.ParquetFile(path).iter_batches(batch_size=512, columns=[column]):
        for messages in batch.column(0).to_pylist():
            yield from _message_pairs(messages, role_key, text_key, history)


def corpus_pairs(dataset: str, files: list[Path]) -> Iterator[tuple[str, str]]:
    """Prompt-response text pairs of a corpus, in corpus order."""
    for path in sorted(files):
        if dataset in ("longreward", "longalign"):
            yield from _jsonl_pairs(path)
        elif dataset in ("lmsys", "lmsys_history", "wildchat"):
            yield from _parquet_pairs(
                path, "conversation", "role", "content", history=dataset == "lmsys_history"
            )
        elif dataset == "openthoughts":
            yield from _parquet_pairs(path, "conversations", "from", "value")
        else:
            raise ValueError(f"Unknown dataset {dataset!r}.")


def token_lengths(
    pairs: Iterator[tuple[str, str]],
    tokenizer: Tokenizer,
    max_pairs: int,
    batch: int = 64,
    min_response: int = 2,
) -> list[tuple[int, int]]:
    """Prompt and response token counts of the valid pairs.

    A pair is valid with a non-empty prompt and at least ``min_response`` response tokens.
    """
    lengths: list[tuple[int, int]] = []
    texts: list[str] = []

    def flush() -> None:
        counts = [len(encoding.ids) for encoding in tokenizer.encode_batch(texts)]
        for prompt, response in zip(counts[0::2], counts[1::2]):
            if prompt >= 1 and response >= min_response:
                lengths.append((prompt, response))
        texts.clear()

    for prompt, response in pairs:
        texts += [prompt, response]
        if len(texts) >= 2 * batch:
            flush()
        if len(lengths) >= max_pairs:
            break
    if texts:
        flush()
    return lengths[:max_pairs]


def select_trees(
    lengths: list[tuple[int, int]], budget: int, group_size: int, trees: int
) -> list[dict]:
    """The ``trees`` pairs closest to ``budget`` tokens per group, as replay trees."""
    ranked = sorted(
        range(len(lengths)),
        key=lambda index: (abs(math.log(budget / (group_size * sum(lengths[index])))), index),
    )
    return [
        {
            "budget": budget,
            "group_size": group_size,
            "prompt_length": lengths[index][0],
            "response_lengths": [lengths[index][1]] * group_size,
        }
        for index in ranked[:trees]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--files", nargs="+", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True, help="tokenizer.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[2**p for p in range(14, 19)])
    parser.add_argument("--group-sizes", type=int, nargs="+", default=[8])
    parser.add_argument("--trees", type=int, default=4, help="trees per budget and group size")
    parser.add_argument("--max-pairs", type=int, default=200_000)
    parser.add_argument(
        "--min-response",
        type=int,
        default=2,
        help="skip pairs with fewer response tokens; a ring gives every rank a part of each response",
    )
    arguments = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(arguments.tokenizer))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    lengths = token_lengths(
        corpus_pairs(arguments.dataset, arguments.files),
        tokenizer,
        arguments.max_pairs,
        min_response=max(arguments.min_response, 2),
    )
    workload = {
        "dataset": arguments.dataset,
        "pairs": len(lengths),
        "prompt_lengths": [prompt for prompt, _ in lengths],
        "response_lengths": [response for _, response in lengths],
        "trees": [
            tree
            for group_size in arguments.group_sizes
            for budget in arguments.budgets
            for tree in select_trees(lengths, budget, group_size, arguments.trees)
        ],
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(workload))
    print(f"{arguments.dataset}: {len(lengths)} pairs, {len(workload['trees'])} trees")


if __name__ == "__main__":
    main()
