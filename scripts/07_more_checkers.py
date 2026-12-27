"""One improvement cycle: is a second checker, or a tuned model, worth its cost?

Everything here is judged on validation prompts only.
"""

import json

import numpy as np

from llm_router import models
from llm_router.config import ROOT
from llm_router.evaluate import Bench, summarise
from llm_router.features import agreement_column, answer_matrix
from llm_router.policy import Outcomes

ONE = "mistralai/mistral-7b-chat"
TWO = "WizardLM/WizardLM-13B-V1.2"


def main() -> None:
    bench = Bench.load()
    config = bench.config
    train, valid = bench.index("train"), bench.index("valid")
    prompts, cheap = bench.table["prompt"].tolist(), bench.reply("cheap")
    agree_one = agreement_column(prompts, cheap, bench.reply(ONE))
    agree_two = agreement_column(prompts, cheap, bench.reply(TWO))
    between = agreement_column(prompts, bench.reply(ONE), bench.reply(TWO))
    base = np.hstack([bench.embeddings, bench.questions, answer_matrix(prompts, cheap)])
    price = models.CostModel(bench.questions[train], bench.cost("strong")[train]).predict(
        bench.questions
    )

    paid_one = bench.cost("cheap") + bench.cost(ONE)
    paid_two = paid_one + bench.cost(TWO)
    q, s = bench.quality("cheap"), bench.quality("strong")
    one = Outcomes(q, paid_one, s, paid_one + bench.cost("strong"))
    two = Outcomes(q, paid_two, s, paid_two + bench.cost("strong"))
    free_two = Outcomes(q, bench.cost("cheap"), s, bench.cost("cheap") + bench.cost("strong"))
    tried = {
        "one checker": (np.hstack([base, agree_one]), one, {}),
        "two checkers": (np.hstack([base, agree_one, agree_two, between]), two, {}),
        "two checkers, if they were free": (
            np.hstack([base, agree_one, agree_two, between]),
            free_two,
            {},
        ),
        "one checker, more trees": (np.hstack([base, agree_one]), one, {"n_estimators": 1000}),
        "one checker, smaller trees": (
            np.hstack([base, agree_one]),
            one,
            {"num_leaves": 12, "n_estimators": 800},
        ),
        "one checker, no embedding": (np.hstack([base[:, 384:], agree_one]), one, {}),
    }
    results = {}
    for name, (x, outcomes, change) in tried.items():
        settings = {**config, "lightgbm": {**config["lightgbm"], **change}}
        score = models.lightgbm_model(x[train], bench.gain[train], settings).predict(x[valid])
        results[name] = summarise(
            score / price[valid], outcomes.take(valid), bench.route_outcomes().take(valid)
        )
        print(name, {k: round(float(v), 3) for k, v in results[name].items()}, flush=True)
    (ROOT / "results" / "more_checkers_valid.json").write_text(
        json.dumps(results, indent=2, default=float)
    )


if __name__ == "__main__":
    main()
