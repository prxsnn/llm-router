"""Does reading the cheap answer before deciding help, once every extra call is paid for?

Three levels of information, each trained the same way:
  question            decide before calling anything (pays for one model)
  question + reply    call the cheap model, look at its reply, then decide
  ... + agreement     also ask a second cheap model and check whether the answers match
"""

import json

import numpy as np

from llm_router import models
from llm_router.config import ROOT
from llm_router.evaluate import Bench, summarise
from llm_router.features import agreement_column, answer_matrix

SECOND_OPINIONS = [
    "mistralai/mistral-7b-chat",
    "WizardLM/WizardLM-13B-V1.2",
    "mistralai/mixtral-8x7b-chat",
    "claude-instant-v1",
    "gpt-3.5-turbo-1106",
]


def main() -> None:
    bench = Bench.load()
    config, seed = bench.config, bench.config["seed"]
    train, valid, test = (bench.index(s) for s in ("train", "valid", "test"))
    prompts = bench.table["prompt"].tolist()
    cheap_reply = bench.reply("cheap")
    gain, route = bench.gain, bench.route_outcomes()

    question = np.hstack([bench.embeddings, bench.questions])
    replied = np.hstack([question, answer_matrix(prompts, cheap_reply)])
    extra = models.CostModel(bench.questions[train], bench.cost("strong")[train])
    price = extra.predict(bench.questions)

    setups = {
        "question only": (question, route),
        "question only, no embedding": (bench.questions, route),
        "question + cheap reply": (replied, bench.cascade_outcomes()),
    }
    agree_alone = {}
    for name in SECOND_OPINIONS:
        agree = agreement_column(prompts, cheap_reply, bench.reply(name))
        agree_alone[name] = agree[:, 0]
        setups[f"+ agreement with {name}"] = (
            np.hstack([replied, agree]),
            bench.cascade_outcomes(name),
        )

    # The same check without the embedding model: only 16 simple numbers per request.
    second = config["models"]["second_opinion"]
    small = np.hstack(
        [bench.questions, answer_matrix(prompts, cheap_reply), agree_alone[second][:, None]]
    )
    setups["answer check, no embedding"] = (small, bench.cascade_outcomes(second))

    scores = {}
    for name, (x, _) in setups.items():
        # Script 03 compared targets; gain per predicted dollar was chosen on validation data.
        predicted = models.lightgbm_model(x[train], gain[train], config).predict(x)
        scores[name] = predicted / price
        row = summarise(scores[name][valid], setups[name][1].take(valid), route.take(valid))
        print("VALID", name, {k: round(float(v), 4) for k, v in row.items()}, flush=True)

    samples = config["evaluation"]["bootstrap_samples"]
    output = {"valid": {}, "test": {}, "agreement_rule_test": {}, "when_answers_agree": {}}
    for name, (_, outcomes) in setups.items():
        output["valid"][name] = summarise(
            scores[name][valid], outcomes.take(valid), route.take(valid)
        )
        output["test"][name] = summarise(
            scores[name][test], outcomes.take(test), route.take(test), samples, seed
        )
        print(
            "TEST",
            name,
            {k: round(float(v), 4) for k, v in output["test"][name].items()},
            flush=True,
        )
    for name, agree in agree_alone.items():
        # The simplest version: no trained model, escalate when the two answers differ.
        outcomes = bench.cascade_outcomes(name)
        output["agreement_rule_test"][name] = summarise(
            1 - agree[test], outcomes.take(test), route.take(test)
        )
        same = agree[test] == 1
        output["when_answers_agree"][name] = {
            "share": same.mean(),
            "cheap_quality_if_same": bench.quality("cheap")[test][same].mean(),
            "cheap_quality_if_different": bench.quality("cheap")[test][~same].mean(),
        }
    (ROOT / "results" / "answer_check.json").write_text(json.dumps(output, indent=2, default=float))
    np.savez(f"{config['data']['dir']}/cascade_scores.npz", **scores)


if __name__ == "__main__":
    main()
