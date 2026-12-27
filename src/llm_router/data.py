"""Download RouterBench, repair its maths labels, and split it."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .answers import last_line, numbers, unwrap

log = logging.getLogger(__name__)

MATHS_TASK = "grade-school-math"
_TASK_FAMILIES = ("mmlu", "hellaswag", "arc-challenge", "winogrande", "mbpp")


def download(config: dict) -> tuple[Path, list[Path]]:
    """Fetch RouterBench and the original GSM8K answers from Hugging Face."""
    from huggingface_hub import hf_hub_download

    folder = config["data"]["dir"]
    bench = hf_hub_download(
        config["data"]["repo"], config["data"]["file"], repo_type="dataset", local_dir=folder
    )
    maths = [
        hf_hub_download(
            config["data"]["gsm8k_repo"], name, repo_type="dataset", local_dir=f"{folder}/gsm8k"
        )
        for name in ("main/train-00000-of-00001.parquet", "main/test-00000-of-00001.parquet")
    ]
    return Path(bench), [Path(p) for p in maths]


def task_family(task: str) -> str:
    """Group RouterBench's 86 tasks into families that share a format."""
    lowered = task.lower()
    for family in _TASK_FAMILIES:
        if lowered.startswith(family):
            return family
    if lowered == MATHS_TASK:
        return "gsm8k"
    if lowered.startswith("chinese"):
        return "chinese"
    return "other"


def _key(question: str) -> str:
    return re.sub(r"\W+", "", question.lower())


def maths_question(prompt: str) -> str:
    """The real question in a GSM8K prompt comes after the worked examples."""
    return prompt.strip().split("\n\n")[-1].replace("Question:", "").strip()


def grade_maths(reply: str, correct: float) -> float:
    """1.0 when the correct number appears in the last line of the reply."""
    return float(any(abs(value - correct) < 1e-6 for value in numbers(last_line(reply))))


def load_table(bench_path: Path, maths_paths: list[Path], models: list[str]) -> pd.DataFrame:
    """One row per prompt, with quality, cost and reply for each requested model.

    RouterBench's scores for its 7,450 GSM8K prompts are partial grades that often mark a
    correct answer 0.5 or 0.75. They are replaced by a check against the original answers.
    The recorded scores are kept in `recorded:` columns so the change can be measured.

    The file is a pickle, which can run code when loaded. Its contents were inspected with
    `pickletools` first: it only builds pandas and numpy objects.
    """
    raw = pd.read_pickle(bench_path)
    table = pd.DataFrame(
        {
            "id": raw["sample_id"].astype(str),
            "task": raw["eval_name"].astype(str),
            "prompt": raw["prompt"].map(unwrap),
        }
    )
    table["family"] = table["task"].map(task_family)
    for model in models:
        table[f"recorded:{model}"] = raw[model].astype(float)
        table[f"cost:{model}"] = raw[f"{model}|total_cost"].astype(float)
        table[f"reply:{model}"] = raw[f"{model}|model_response"].map(unwrap)
        table[f"quality:{model}"] = table[f"recorded:{model}"]

    answers = pd.concat([pd.read_parquet(path) for path in maths_paths])
    correct = {
        _key(q): numbers(a.split("####")[-1])[-1]
        for q, a in zip(answers["question"], answers["answer"], strict=True)
    }
    is_maths = table["task"] == MATHS_TASK
    gold = table.loc[is_maths, "prompt"].map(lambda p: correct.get(_key(maths_question(p))))
    if gold.isna().any():
        raise ValueError(f"{gold.isna().sum()} maths prompts have no matching GSM8K answer")
    for model in models:
        replies = table.loc[is_maths, f"reply:{model}"]
        table.loc[is_maths, f"quality:{model}"] = [
            grade_maths(reply, value) for reply, value in zip(replies, gold, strict=True)
        ]
    log.info("Regraded %d maths prompts", is_maths.sum())
    return table


def add_split(table: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Split by task, so each split has the same mix, and keep repeated prompts together."""
    table = table.copy()
    table["group"] = table["prompt"].map(_key).factorize()[0]
    return split_groups(table, config)


def split_groups(table: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Give every `group` to one split, at random within its `task`."""
    rng = np.random.default_rng(config["seed"])
    first = table.drop_duplicates("group")
    assignment: dict[int, str] = {}
    for _, rows in first.groupby("task", sort=True):
        groups = rng.permutation(rows["group"].to_numpy())
        train_end = round(len(groups) * config["split"]["train"])
        valid_end = train_end + round(len(groups) * config["split"]["valid"])
        for position, group in enumerate(groups):
            assignment[group] = (
                "train" if position < train_end else "valid" if position < valid_end else "test"
            )
    return table.assign(split=table["group"].map(assignment))
