"""The second benchmark, LLMRouterBench, with answers and costs of models of 2025, and the router's
recipe for such models.

The archive unpacks to 7 GB, so it is read as a stream and only the needed records are kept.
"""

from __future__ import annotations

import json
import logging
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

from . import two_stage
from .answers import asked_answer, has_options
from .config import load_config
from .evaluate import Bench
from .features import agreement_column, answer_matrix, question_matrix
from .models import TreeCostModel, lightgbm_model
from .policy import Outcomes

log = logging.getLogger(__name__)

# US dollars per million tokens, [input, output]. The recorded costs follow these prices, except
# that a few files used another one. Costs are therefore computed again, with one price per model.
PRICES = {
    "gpt-5": (1.25, 10),
    "gemini-2.5-pro": (1.25, 10),
    "claude-sonnet-4": (3, 15),
    "gpt-5-chat": (1.25, 10),
    "gemini-2.5-flash": (0.30, 2.50),
    "glm-4.6": (0.60, 2.20),
    "kimi-k2-0905": (0.50, 2.00),
    "deepseek-r1-0528": (0.50, 2.15),
    "deepseek-v3.1-terminus": (0.27, 1.00),
    "deepseek-v3-0324": (0.25, 0.88),
    "intern-s1": (0.18, 0.54),
    "qwen3-235b-a22b-2507": (0.09, 0.58),
}
ROUTER = "openrouter"  # a commercial router that picked a model for each question itself
STRONG, FIRST, SECOND = "gpt-5", "qwen3-235b-a22b-2507", "deepseek-v3.1-terminus"  # the choice
CHEAP = ["qwen3-235b-a22b-2507", "deepseek-v3.1-terminus", "deepseek-v3-0324", "kimi-k2-0905"]
REPLIES = [*CHEAP, "gpt-5-chat", "gemini-2.5-flash", STRONG]  # whose texts are kept

# Folder in the archive: name here. Left out: runs of whole agents (SWE-bench, tau2-bench), which
# have no single answer to check, and the parts of ArenaHard, which would count twice.
DATASETS = {
    "simpleqa/test": "simpleqa",  # short questions about facts
    "mmlupro/test_3000": "mmlu-pro",  # exam questions with ten options
    "hle/test": "hle",  # Humanity's Last Exam, expert questions
    "livecodebench/": "livecodebench",  # programming tasks, graded by running tests
    "arenahard/": "arena-hard",  # open requests, graded by a judge model
    "gpqa/": "gpqa",  # science questions with four options
    "livemathbench/": "livemathbench",
    "aime/": "aime",  # maths olympiad
}


def read_archive(path: Path) -> pd.DataFrame:
    """One row per question, with quality, cost and output tokens of every model."""
    parts: dict[str, list[pd.DataFrame]] = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not (member.isfile() and member.name.endswith(".json")):
                continue
            folders = member.name.split("/")
            model, inside = folders[-2], "/".join(folders[1:])
            dataset = next((name for key, name in DATASETS.items() if inside.startswith(key)), None)
            if dataset is None or model not in {*PRICES, ROUTER}:
                continue
            records = json.load(archive.extractfile(member))["records"]
            log.info("%s %s %d", dataset, model, len(records))
            parts.setdefault(model, []).append(_columns(records, dataset, model))
    table = None
    for model, frames in parts.items():
        frame = pd.concat(frames, ignore_index=True)
        if table is None:
            table = frame
            continue
        # The same number must mean the same question for every model.
        both = table[["id", "question"]].merge(frame[["id", "question"]], on="id")
        if (both["question_x"] != both["question_y"]).mean() > 0.001 or len(both) != len(table):
            raise ValueError(f"The questions of {model} do not match those of the other models")
        table = table.merge(frame.drop(columns=["task", "question", "prompt"]), on="id")
    return table


def _columns(records: list[dict], dataset: str, model: str) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "id": [f"{dataset}/{r['index']}" for r in records],
            "task": dataset,
            "question": [str(r["origin_query"]) for r in records],
            "prompt": [str(r["prompt"]) for r in records],
            f"quality:{model}": [float(r["score"]) for r in records],
            f"tokens:{model}": [max(r["completion_tokens"] or 0, 0) for r in records],
        }
    )
    if model == ROUTER:
        frame[f"cost:{model}"] = [float(r["cost"]) for r in records]
    else:
        read, write = PRICES[model]
        tokens_in = np.array([max(r["prompt_tokens"] or 0, 0) for r in records])
        frame[f"cost:{model}"] = (tokens_in * read + frame[f"tokens:{model}"] * write) / 1e6
    if model in REPLIES:
        frame[f"reply:{model}"] = [str(r["raw_output"] or "") for r in records]
    return frame


def twin_groups(tasks: list[str], questions: list[str], limit: float) -> np.ndarray:
    """A group number per question. Questions with nearly the same text get the same one.

    Two texts are compared by the groups of 4 and 5 letters they share. Groups grow through their
    members: if A is like B and B is like C, all three stay together.
    """
    tasks = np.array(tasks)
    links = [np.arange(len(tasks))], [np.arange(len(tasks))]
    for task in np.unique(tasks):
        rows = np.flatnonzero(tasks == task)
        letters = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(4, 5), sublinear_tf=True, dtype=np.float32
        ).fit_transform([questions[i] for i in rows])
        for start in range(0, len(rows), 500):
            alike = (letters[start : start + 500] @ letters.T).toarray() >= limit
            a, b = np.nonzero(alike)
            links[0].append(rows[a + start])
            links[1].append(rows[b])
    a, b = (np.concatenate(side) for side in links)
    pairs = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(tasks), len(tasks)))
    return connected_components(pairs, directed=False)[1]


@dataclass
class Data:
    """The questions, and everything about three models that does not depend on the split."""

    bench: Bench
    replied: np.ndarray  # features of the question and of the cheap answer
    checked: np.ndarray  # the same, and the agreement with the second cheap model if it was asked
    asked: np.ndarray  # whether the second cheap model is asked at all

    @classmethod
    def load(cls, *models: str, ask: str = "multiple choice") -> Data:
        folder = f"{load_config()['data']['dir']}/models_of_2025"
        return cls.of(pd.read_parquet(f"{folder}/table.parquet"), *models, ask=ask)

    @classmethod
    def of(
        cls,
        table: pd.DataFrame,
        strong: str = STRONG,
        cheap: str = FIRST,
        second: str = SECOND,
        ask: str = "multiple choice",
    ) -> Data:
        """`ask` says when the second cheap model is asked: always, never, or on multiple choice."""
        config = load_config()
        config["lightgbm"] |= config["recent"]["lightgbm"]
        prompts = table["prompt"].tolist()
        models = {"strong": strong, "cheap": cheap, "second_opinion": second}
        bench = Bench(table, {**config, "models": models}, question_matrix(prompts), None)
        first, other = bench.reply("cheap"), bench.reply("second_opinion")
        replied = np.hstack([bench.questions, answer_matrix(prompts, first)])
        marked = [[asked_answer(reply) for reply in replies] for replies in (first, other)]
        choice = np.array([has_options(prompt) for prompt in prompts])
        asked = {"always": choice | True, "never": choice & False, "multiple choice": choice}[ask]
        agree = np.where(asked[:, None], agreement_column(prompts, *marked), np.nan)
        return cls(bench, replied, np.hstack([replied, agree.astype(np.float32)]), asked)

    def second_cost(self) -> np.ndarray:
        return self.bench.cost("second_opinion") * self.asked

    def check_outcomes(self) -> Outcomes:
        """Call the cheap model, and the second one if it is asked, then keep or escalate."""
        bench = self.bench
        paid = bench.cost("cheap") + self.second_cost()
        return Outcomes(
            bench.quality("cheap"), paid, bench.quality("strong"), paid + bench.cost("strong")
        )

    def part(self, scores: tuple[np.ndarray, np.ndarray], rows: np.ndarray) -> tuple:
        """What `two_stage` needs to know about these questions."""
        paid = self.bench.cost("cheap"), self.second_cost(), self.bench.cost("strong")
        costs = two_stage.Costs(*(cost[rows] for cost in paid))
        quality = self.bench.quality("cheap")[rows], self.bench.quality("strong")[rows]
        return scores[0][rows], scores[1][rows], *quality, costs


@dataclass
class Trained:
    """Two decisions with two models each: what the strong model would add, and what it charges."""

    gain: list  # before any call, and after the cheap answers
    price: list[TreeCostModel]

    @classmethod
    def fit(cls, data: Data, train: np.ndarray, config: dict | None = None) -> Trained:
        bench, config = data.bench, config or data.bench.config
        cost = bench.cost("strong")[train]
        return cls(
            [
                lightgbm_model(x[train], bench.gain[train], config)
                for x in (bench.questions, data.checked)
            ],
            [TreeCostModel(x[train], cost, config) for x in (bench.questions, data.replied)],
        )

    def scores(self, data: Data) -> tuple[np.ndarray, np.ndarray]:
        """The expected gain per dollar of every question, at both decisions."""
        before, after = self.gain
        return (
            before.predict(data.bench.questions) / self.price[0].predict(data.bench.questions),
            after.predict(data.checked) / self.price[1].predict(data.replied),
        )
