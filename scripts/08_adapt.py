"""How many graded examples of a new kind of question does the router need to become useful?

A family is removed from training, then a small random sample of it is added back.
Uses the final model (no embedding), repeated over five random samples.
"""

import json

import numpy as np

from llm_router import models
from llm_router.config import ROOT
from llm_router.evaluate import Bench, summarise
from llm_router.features import agreement_column, answer_matrix

FAMILIES = ["mmlu", "hellaswag", "gsm8k"]  # the three with at least 1,000 test prompts
SIZES = [0, 50, 100, 250, 500, 1000]
REPEATS = 5


def main() -> None:
    bench = Bench.load()
    config = bench.config
    prompts, cheap = bench.table["prompt"].tolist(), bench.reply("cheap")
    agree = agreement_column(prompts, cheap, bench.reply("second_opinion"))
    x = np.hstack([bench.questions, answer_matrix(prompts, cheap), agree])
    route, cascade = bench.route_outcomes(), bench.cascade_outcomes("second_opinion")
    family = bench.table["family"].to_numpy()
    train = np.zeros(len(x), bool)
    train[bench.index("train")] = True
    test = np.zeros(len(x), bool)
    test[bench.index("test")] = True
    results = {}
    for held_out in FAMILIES:
        others = np.flatnonzero(train & (family != held_out))
        pool = np.flatnonzero(train & (family == held_out))
        target = np.flatnonzero(test & (family == held_out))
        for size in SIZES:
            gains = []
            for repeat in range(1 if size == 0 else REPEATS):
                rng = np.random.default_rng(config["seed"] + repeat)
                rows = np.concatenate([others, rng.choice(pool, size, replace=False)])
                # New examples are few, so each one counts five times.
                weight = np.where(np.isin(rows, pool), 5.0, 1.0)
                price = models.CostModel(bench.questions[rows], bench.cost("strong")[rows])
                model = models.lightgbm_model(x[rows], bench.gain[rows], config, weight=weight)
                score = model.predict(x[target]) / price.predict(bench.questions[target])
                gains.append(
                    summarise(score, cascade.take(target), route.take(target))["gain_captured"]
                )
            results.setdefault(held_out, {})[size] = {
                "mean": float(np.mean(gains)),
                "low": float(min(gains)),
                "high": float(max(gains)),
            }
            print(held_out, size, np.round(gains, 3), flush=True)
    (ROOT / "results" / "adapt.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
