"""Train the router for models of 2023, and prove that the saved files match the results."""

import json

import numpy as np

from llm_router import models, two_stage
from llm_router.bundle import Router
from llm_router.config import ROOT
from llm_router.evaluate import Bench
from llm_router.features import agreement_column, answer_matrix


def main() -> None:
    bench = Bench.load()
    config = bench.config
    train, valid, test = (bench.index(s) for s in ("train", "valid", "test"))
    prompts, cheap = bench.table["prompt"].tolist(), bench.reply("cheap")
    second = bench.reply("second_opinion")
    question = bench.questions
    checked = np.hstack(
        [question, answer_matrix(prompts, cheap), agreement_column(prompts, cheap, second)]
    )
    price_model = models.CostModel(question[train], bench.cost("strong")[train])
    price = price_model.predict(question)
    question_model = models.lightgbm_model(question[train], bench.gain[train], config)
    check_model = models.lightgbm_model(checked[train], bench.gain[train], config)
    before = question_model.predict(question) / price
    after = check_model.predict(checked) / price

    def part(rows: np.ndarray) -> tuple:
        costs = two_stage.Costs(
            *(bench.cost(r)[rows] for r in ("cheap", "second_opinion", "strong"))
        )
        return (
            before[rows],
            after[rows],
            bench.quality("cheap")[rows],
            bench.quality("strong")[rows],
            costs,
        )

    plans, report, by_gap, gap_report = two_stage.fit_plans(
        config["plans"], config["gaps"], part(valid), part(test)
    )
    (ROOT / "results" / "plans_by_gap.json").write_text(json.dumps(gap_report, indent=2))
    router = Router(
        question_model.booster_,
        check_model.booster_,
        Router.export_cost_model(price_model),
        plans,
        {
            "trained_on": config["models"],
            "training_prompts": len(train),
            "test_results": report,
            "test_results_by_gap": gap_report,
        },
        by_gap,
    )
    router.save(ROOT / "models" / "2023")

    # The saved files must decide exactly as the experiment did.
    loaded = Router.load(ROOT / "models" / "2023")
    rows = np.random.default_rng(config["seed"]).choice(test, 300, replace=False)
    for i in rows:
        assert np.isclose(loaded.before(prompts[i], "0.4").score, before[i], rtol=1e-4)
        assert np.isclose(
            loaded.after(prompts[i], cheap[i], second[i], "0.4").score, after[i], rtol=1e-4
        )
    print(
        json.dumps(report, indent=2), "\nsaved files match the experiment on", len(rows), "prompts"
    )


if __name__ == "__main__":
    main()
