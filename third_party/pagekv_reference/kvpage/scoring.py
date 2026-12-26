# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
RULER's string-match scoring, vendored from `evaluation/benchmarks/ruler/calculate_metrics.py`.

Kept byte-compatible with the parent harness, because the whole point of matching it is that a score
here is comparable to the published grids. Two details are easy to get wrong and both change the
number:

- **`qa_*` tasks score differently from the rest.** They take credit if ANY reference string appears;
  every other task takes the FRACTION of reference strings that appear. Using one rule for all tasks
  shifts the mean by several points.
- **The reported mean is over TASKS, not rows.** With 13 tasks and 100 rows the per-task row counts are
  uneven, so a row-weighted mean is a different quantity. It also means a run that samples only one
  task reports that task's accuracy as "RULER".
"""

import re

import pandas as pd

# Control characters are stripped before matching, as the parent harness does.
CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def string_match_part(predictions: list[str], references: list[list[str]]) -> float:
    """Credit if ANY reference appears in the prediction. Used for `qa_*`."""
    hits = sum(
        max(1.0 if reference.lower() in prediction.lower() else 0.0 for reference in group)
        for prediction, group in zip(predictions, references)
    )
    return round(hits / len(predictions) * 100, 2)


def string_match_all(predictions: list[str], references: list[list[str]]) -> float:
    """Credit for the FRACTION of references that appear. Used for every non-`qa_*` task."""
    hits = sum(
        sum(1.0 if reference.lower() in prediction.lower() else 0.0 for reference in group) / len(group)
        for prediction, group in zip(predictions, references)
    )
    return round(hits / len(predictions) * 100, 2)


def calculate_metrics(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    """
    Per-task `string_match`, from a frame of `task` / `answer` / `predicted_answer` rows.

    Returns
    -------
    dict[str, dict[str, float]]
        `{task: {"string_match": score}}`. The caller takes the unweighted mean over tasks.
    """
    frame = frame.copy()
    frame["predicted_answer"] = frame["predicted_answer"].apply(
        lambda text: CONTROL_CHARS.sub("", str(text).strip()).strip()
    )
    scores: dict[str, dict[str, float]] = {}
    for task, group in frame.groupby("task"):
        metric = string_match_part if task.split("_")[0] == "qa" else string_match_all
        scores[task] = {
            "string_match": metric(group["predicted_answer"].tolist(), group["answer"].tolist())
        }
    return scores
