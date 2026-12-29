"""Train the router that the gateway serves, on the benchmark with models of 2025.

The recipe and the split are those of script 17. The saved files must decide exactly as the
experiment did.
"""

import json

import numpy as np

from llm_router import two_stage
from llm_router.bundle import Router
from llm_router.config import ROOT
from llm_router.kinds import GROUPS, Kinds
from llm_router.recent import Data, Trained

FOLDER = ROOT / "models" / "2025"


def main() -> None:
    data = Data.load()
    bench, config = data.bench, data.bench.config
    train, valid, test = (bench.index(s) for s in ("train", "valid", "test"))
    trained = Trained.fit(data, train)
    scores = trained.scores(data)
    plans, report, by_gap, gap_report = two_stage.fit_plans(
        config["recent"]["plans"], config["gaps"], data.part(scores, valid), data.part(scores, test)
    )
    Router(
        trained.gain[0].booster_,
        trained.gain[1].booster_,
        None,
        plans,
        {
            "trained_on": config["models"],
            "second_opinion": "multiple choice",
            "training_prompts": len(train),
            "test_results": report,
            "test_results_by_gap": gap_report,
        },
        by_gap,
        tuple(price.model.booster_ for price in trained.price),
        Kinds.fit(
            bench.table["question"].iloc[train].tolist(),
            [GROUPS.get(t, "other") for t in bench.table["task"].iloc[train]],
            config["seed"],
        ),
    ).save(FOLDER)
    path = ROOT / "results" / "models_of_2025" / "plans_by_gap.json"
    path.write_text(json.dumps(gap_report, indent=2))

    loaded = Router.load(FOLDER)
    prompts, cheap = bench.table["prompt"].tolist(), bench.reply("cheap")
    second = bench.reply("second_opinion")
    rows = np.random.default_rng(config["seed"]).choice(test, 300, replace=False)
    for i in rows:
        before = loaded.before(prompts[i], "0.4").score
        after = loaded.after(prompts[i], cheap[i], second[i], "0.4").score
        assert np.isclose(before, scores[0][i], rtol=1e-4)
        assert np.isclose(after, scores[1][i], rtol=1e-4)
    print(json.dumps(report, indent=2))
    print("saved files match the experiment on", len(rows), "questions")


if __name__ == "__main__":
    main()
