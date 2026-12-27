"""Is the test result real? Look for leaks between the splits, and measure what each leak would do.

    python scripts/15_leakage_checks.py

1. Near-duplicates: prompts that differ in a few words, like the twin sentences of Winogrande. The
   split only kept exact repeats together. Count them, leave them out of the test, and split again
   with them kept together.
2. Luck of the split: the same experiment on ten other random splits.
3. Leaks on purpose: what the result would be with the mistakes that are easy to make here.
4. How much training data is needed.

It uses only the features of the final router, so it needs no embeddings.
"""

import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

from llm_router import models, two_stage
from llm_router.config import ROOT, load_config
from llm_router.data import maths_question
from llm_router.evaluate import perfect_curve
from llm_router.features import agreement_column, answer_matrix, question_matrix
from llm_router.policy import Outcomes, gain_captured

ALIKE = 0.8  # cosine of the character 4-grams from which two prompts count as near-duplicates
PLAN = 0.4
OUT = ROOT / "results" / "leakage_checks.json"


def core(prompt: str, family: str) -> str:
    """The prompt without the instructions that every prompt of its task shares."""
    if family == "gsm8k":
        return maths_question(prompt)
    text = prompt.replace("Please answer with the letter of the correct answer.", "")
    return text.split("Print only a single choice")[0].strip()


def near_duplicates(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of rows that are nearly the same text, looked for inside each family."""
    first, second = [], []
    for family, rows in table.groupby("family").indices.items():
        texts = [core(p, family) for p in table["prompt"].iloc[rows]]
        grams = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(4, 4) if family != "chinese" else (1, 2),
            sublinear_tf=True, dtype=np.float32, max_df=1.0 if len(rows) < 500 else 0.2,
        ).fit_transform(texts)  # fmt: skip
        for start in range(0, len(rows), 1000):
            close = (grams[start : start + 1000] @ grams.T).tocoo()
            keep = (close.data >= ALIKE) & (close.row + start < close.col)
            first.append(rows[close.row[keep] + start])
            second.append(rows[close.col[keep]])
    return np.concatenate(first), np.concatenate(second)


class Data:
    """The columns of the final router, for the whole table."""

    def __init__(self) -> None:
        self.config = load_config()
        self.table = pd.read_parquet(ROOT / "data" / "table.parquet")
        roles = self.config["models"]
        prompts = self.table["prompt"].tolist()
        reply = {r: self.table[f"reply:{m}"].tolist() for r, m in roles.items()}
        self.question = question_matrix(prompts)
        self.agree = agreement_column(prompts, reply["cheap"], reply["second_opinion"])
        self.checked = np.hstack(
            [self.question, answer_matrix(prompts, reply["cheap"]), self.agree]
        )
        self.quality = {r: self.table[f"quality:{m}"].to_numpy() for r, m in roles.items()}
        self.cost = {r: self.table[f"cost:{m}"].to_numpy() for r, m in roles.items()}
        self.gain = self.quality["strong"] - self.quality["cheap"]

    def costs(self, rows: np.ndarray) -> two_stage.Costs:
        return two_stage.Costs(*(self.cost[r][rows] for r in ("cheap", "second_opinion", "strong")))

    def captured(self, score: np.ndarray, rows: np.ndarray, checked: bool = True) -> float:
        """The share of the possible gain over random routing, on these prompts."""
        q, s = self.quality["cheap"][rows], self.quality["strong"][rows]
        cheap, second, strong = (self.cost[r][rows] for r in ("cheap", "second_opinion", "strong"))
        route = Outcomes(q, cheap, s, strong)
        paid = cheap + second
        outcome = Outcomes(q, paid, s, paid + strong) if checked else route
        return gain_captured(
            score,
            outcome,
            (cheap.mean(), q.mean()),
            (strong.mean(), s.mean()),
            perfect_curve(route),
        )

    def run(self, train, valid, test, *, price=None, fit_on=None, seed=None) -> dict:
        """Train on `train`, fix the limits on `valid`, and report on `test`."""
        if price is None:
            price = models.CostModel(self.question[train], self.cost["strong"][train]).predict(
                self.question
            )
        one = models.lightgbm_model(self.question[train], self.gain[train], self.config, seed=seed)
        two = models.lightgbm_model(self.checked[train], self.gain[train], self.config, seed=seed)
        before, after = one.predict(self.question) / price, two.predict(self.checked) / price

        def part(rows):
            return (before[rows], after[rows], self.quality["cheap"][rows],
                    self.quality["strong"][rows], self.costs(rows))  # fmt: skip

        fit_on = valid if fit_on is None else fit_on
        limits = two_stage.fit(PLAN * self.cost["strong"][fit_on].mean(), *part(fit_on))
        got = two_stage.apply(limits, *part(test))
        s, c = self.quality["strong"][test].mean(), self.quality["cheap"][test].mean()
        strong, cheap = self.cost["strong"][test].mean(), self.cost["cheap"][test].mean()
        mix = c + (got["cost"] - cheap) / (strong - cheap) * (s - c)
        self.last = {
            "after": after,
            "before": before,
            "got": got,
            "gain": two.predict(self.checked),
        }
        return {
            "test_prompts": len(test),
            "cost_share": got["cost"] / strong,
            "quality_kept": got["quality"] / s,
            "random_mix_keeps": mix / s,
            "gain_captured": self.captured(after[test], test),
            "gain_captured_question_only": self.captured(before[test], test, checked=False),
        }


def random_split(table: pd.DataFrame, group: np.ndarray, config: dict, seed: int) -> np.ndarray:
    """60/20/20 within each task, by groups. The task of a group is the task of its first prompt."""
    rng = np.random.default_rng(seed)
    first = pd.DataFrame({"group": group, "task": table["task"].to_numpy()}).drop_duplicates(
        "group"
    )
    part = {}
    for _, rows in first.groupby("task", sort=True):
        order = rng.permutation(rows["group"].to_numpy())
        a = round(len(order) * config["split"]["train"])
        b = a + round(len(order) * config["split"]["valid"])
        for i, g in enumerate(order):
            part[g] = "train" if i < a else "valid" if i < b else "test"
    return np.array([part[g] for g in group])


def three(split: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(split == s) for s in ("train", "valid", "test")]


def show(name: str, row: dict) -> dict:
    row = {k: round(float(v), 4) if not isinstance(v, int) else v for k, v in row.items()}
    print(f"{name:58s}", row, flush=True)
    return row


def main() -> None:
    data = Data()
    table, config = data.table, data.config
    split = table["split"].to_numpy()
    train, valid, test = three(split)
    out = {"as reported": show("as reported", data.run(train, valid, test))}
    gain = data.last["gain"]

    # 1. Near-duplicates
    a, b = near_duplicates(table)
    exact = table["group"].to_numpy()
    n = len(table)
    links = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    group = connected_components(links, directed=False)[1]
    crossing = split[a] != split[b]
    seen = np.zeros(n, dtype=bool)  # test prompts with a near-twin among the training prompts
    for x, y in ((a, b), (b, a)):
        seen[x[(split[x] == "test") & (split[y] == "train")]] = True
    family = table["family"].to_numpy()
    twins = {
        "alike_from": ALIKE,
        "pairs": len(a),
        "pairs_in_different_splits": int(crossing.sum()),
        "exact_repeats_among_them": int((exact[a] == exact[b]).sum()),
        "prompts_with_a_near_twin": int(len(np.unique(np.concatenate([a, b])))),
        "test_prompts_with_a_near_twin_in_training": int(seen.sum()),
        "share_of_test_by_family": {
            f: round(float(seen[test][family[test] == f].mean()), 4) for f in np.unique(family)
        },
        "largest_group": int(np.bincount(group).max()),
    }
    # Same trained router, scored on the test prompts that have no near-twin in training.
    clean = test[~seen[test]]
    out["same router, without test prompts that have a near-twin"] = show(
        "without near-twins", data.run(train, valid, clean)
    )
    out["split again, near-twins kept together"] = show(
        "near-twins kept together", data.run(*three(random_split(table, group, config, 42)))
    )
    print(json.dumps(twins, indent=1))
    out["near_duplicates"] = twins

    # 2. Ten other splits, always with near-duplicates kept together.
    rows = [data.run(*three(random_split(table, group, config, s))) for s in range(10)]
    frame = pd.DataFrame(rows)
    out["ten random splits"] = {
        k: {"mean": round(frame[k].mean(), 4), "sd": round(frame[k].std(), 4),
            "low": round(frame[k].min(), 4), "high": round(frame[k].max(), 4)}
        for k in ("cost_share", "quality_kept", "random_mix_keeps", "gain_captured",
                  "gain_captured_question_only")
    }  # fmt: skip
    print(json.dumps(out["ten random splits"], indent=1), flush=True)

    # 3. Leaks on purpose
    true_price = np.maximum(data.cost["strong"], 1e-7)
    leaks = {
        "limits chosen on the test prompts": data.run(train, valid, test, fit_on=test),
        "ranked by the true bill, known only afterwards": data.run(
            train, valid, test, price=true_price
        ),
        "trained on the test prompts too": data.run(np.concatenate([train, test]), valid, test),
    }
    out["leaks on purpose"] = {k: show(k, v) for k, v in leaks.items()}

    # 4. Learning curve
    rng = np.random.default_rng(42)
    order = rng.permutation(train)
    out["learning curve"] = {}
    for size in (250, 500, 1000, 2500, 5000, 10000, len(train)):
        out["learning curve"][size] = show(
            f"trained on {size}", data.run(np.sort(order[:size]), valid, test)
        )

    # 5. Calibration: does the predicted gain mean what it says?
    bins = pd.qcut(gain[test], 10, duplicates="drop")
    table_ = pd.DataFrame({"predicted": gain[test], "real": data.gain[test]}).groupby(
        bins, observed=True
    )
    out["calibration of the predicted gain, tenths of the test prompts"] = [
        [round(float(p), 3), round(float(r), 3)] for p, r in table_.mean().to_numpy()
    ]
    print(out["calibration of the predicted gain, tenths of the test prompts"])
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
