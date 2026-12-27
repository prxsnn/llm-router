"""Hold out one whole family of tasks, train on the rest, and test on the family never seen.

Usage: python scripts/05_unseen_families.py [family ...]   (one results file per family)
"""

import json
import sys

import numpy as np

from llm_router import models
from llm_router.config import ROOT
from llm_router.evaluate import Bench, summarise
from llm_router.features import agreement_column, answer_matrix

FAMILIES = ["mmlu", "hellaswag", "gsm8k", "arc-challenge", "winogrande", "mbpp", "chinese"]


def main() -> None:
    bench = Bench.load()
    config = bench.config
    second = config["models"]["second_opinion"]
    prompts, cheap_reply = bench.table["prompt"].tolist(), bench.reply("cheap")
    agree = agreement_column(prompts, cheap_reply, bench.reply(second))
    question = np.hstack([bench.embeddings, bench.questions])
    reply = np.hstack([bench.questions, answer_matrix(prompts, cheap_reply), agree])
    checked = np.hstack([bench.embeddings, reply])
    route, cascade = bench.route_outcomes(), bench.cascade_outcomes(second)
    family = bench.table["family"].to_numpy()
    is_train = (bench.table["split"] == "train").to_numpy()
    is_test = (bench.table["split"] == "test").to_numpy()

    folder = ROOT / "results" / "unseen_families"
    folder.mkdir(exist_ok=True)
    for held_out in sys.argv[1:] or FAMILIES:
        target = np.flatnonzero((family == held_out) & is_test)
        row = {"prompts": len(target), "gain_from_strong": float(bench.gain[target].mean())}
        for name, x, outcomes in (
            ("question", question, route),
            ("question, no embedding", bench.questions, route),
            ("answer check", checked, cascade),
            ("answer check, no embedding", reply, cascade),
        ):
            for setting, rows in (
                ("seen", np.flatnonzero(is_train)),
                ("unseen", np.flatnonzero(is_train & (family != held_out))),
            ):
                price = models.CostModel(bench.questions[rows], bench.cost("strong")[rows])
                score = models.lightgbm_model(x[rows], bench.gain[rows], config).predict(x[target])
                score = score / price.predict(bench.questions[target])
                row[f"{name}, {setting}"] = summarise(
                    score,
                    outcomes.take(target),
                    route.take(target),
                    config["evaluation"]["bootstrap_samples"],
                    config["seed"],
                )
        row["agreement rule, no training"] = summarise(
            1 - agree[target, 0],
            cascade.take(target),
            route.take(target),
            config["evaluation"]["bootstrap_samples"],
            config["seed"],
        )
        (folder / f"{held_out}.json").write_text(json.dumps(row, indent=2, default=float))
        print(
            held_out,
            row["prompts"],
            {k: round(v["gain_captured"], 3) for k, v in row.items() if isinstance(v, dict)},
            flush=True,
        )


if __name__ == "__main__":
    main()
