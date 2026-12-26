# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the RULER-16K prompt file that ruler_kmeans.py reads.

Downloads the public simonjegou/ruler dataset, draws a fixed sample of each of
the 13 tasks, and tokenizes it for Muse-Glimmer-30B. The output is deterministic.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

DATASET = "simonjegou/ruler"
DATASET_REVISION = "24adceac8a0e6532936e8d721cd9e9084d2e4686"
DATASET_FILE = "16384/test-00000-of-00001.parquet"

# Marks where the context ends inside the rendered chat template.
BOUNDARY = "<<<END-OF-CONTEXT>>>"
# Muse's generation prompt stops mid-header; this completes it so that the
# answer prefix lands in the reply to the user.
ASSISTANT_HEADER = " to=user<|message|>"
# RULER's own cwe prefix also appears in the cwe context, in front of the
# example's answer, and the model copies that answer. This wording avoids it.
ANSWER_PREFIX = {
    "cwe": "Answer: The top 10 words that appear most often in the above list are:\n"
}


def sample_rows(frame, rows_per_task):
    return (
        frame.sample(frac=1.0, random_state=42)
        .groupby("task", sort=True)
        .head(rows_per_task)
        .sort_values("task", kind="stable")
        .reset_index(drop=True)
    )


def build_row(tokenizer, index, row):
    """Tokenize the context and the question separately, so that the boundary is exact."""
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["context"] + BOUNDARY}],
        add_generation_prompt=True,
        tokenize=False,
    )
    before, after = prompt.split(BOUNDARY)
    prefix = ANSWER_PREFIX.get(row["task"], row["answer_prefix"])
    context = tokenizer.encode(before, add_special_tokens=False)
    question = tokenizer.encode(
        row["question"] + after + ASSISTANT_HEADER + prefix, add_special_tokens=False
    )
    return {
        "id": index,
        "source": {"task": row["task"], "answer": list(row["answer"])},
        "prompt_ids": context + question,
        "context_length": len(context),
        "max_tokens": int(row["max_new_tokens"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Muse-Glimmer-30B path, for its tokenizer")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows-per-task", type=int, default=10)
    args = parser.parse_args()

    path = hf_hub_download(
        DATASET, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION
    )
    frame = sample_rows(pd.read_parquet(path), args.rows_per_task)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rows = [build_row(tokenizer, index, row) for index, row in frame.iterrows()]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    args.output.write_bytes(data)
    print(f"{len(rows)} prompts, sha256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
