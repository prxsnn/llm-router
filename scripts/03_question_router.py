"""Question-only routing: baselines, prompt end vs start, and what the model should predict.

Choices are made on the validation split. The chosen setup and the baselines are then
scored once on the test split.
"""

import json

import numpy as np

from llm_router import models
from llm_router.config import ROOT
from llm_router.evaluate import Bench, perfect_curve, summarise
from llm_router.policy import curve

PER_DOLLAR = [
    "task average (needs task name)",
    "tf-idf + logistic regression",
    "embedding + logistic regression",
    "nearest neighbours, k=100",
    "lightgbm, end",
    "target: cheap model is wrong",
    "target: strong model is better",
]


def show(name: str, row: dict) -> None:
    print(f"{name:42s}", {k: round(float(v), 4) for k, v in row.items()}, flush=True)


def main() -> None:
    bench = Bench.load("tail")
    config, seed = bench.config, bench.config["seed"]
    train, valid, test = (bench.index(s) for s in ("train", "valid", "test"))
    head = np.load(f"{config['data']['dir']}/embeddings_head.npy")
    questions, gain = bench.questions, bench.gain
    prompts = bench.table["prompt"].to_numpy()
    better = (gain > 0).astype(int)
    features = {
        "end": np.hstack([bench.embeddings, questions]),
        "start": np.hstack([head, questions]),
        "both": np.hstack([bench.embeddings, head, questions]),
        "shape only": questions,
    }
    route = bench.route_outcomes()
    on_valid, on_test = {}, {}
    scores_valid, scores_test = {}, {}

    def record(name: str, valid_score: np.ndarray, test_score: np.ndarray) -> None:
        on_valid[name] = summarise(valid_score, route.take(valid), route.take(valid))
        scores_valid[name], scores_test[name] = valid_score, test_score
        show(name, on_valid[name])

    # Baselines
    task = bench.table["task"].to_numpy()
    record(
        "task average (needs task name)",
        *models.task_average_scores(task[train], gain[train], task[valid], task[test]),
    )
    record(
        "tf-idf + logistic regression",
        *models.tfidf_scores(
            prompts[train], better[train], prompts[valid], prompts[test], seed=seed
        ),
    )
    record(
        "embedding + logistic regression",
        *models.logistic_scores(
            bench.embeddings[train],
            better[train],
            bench.embeddings[valid],
            bench.embeddings[test],
            seed=seed,
        ),
    )
    for k in (10, 30, 100):
        record(
            f"nearest neighbours, k={k}",
            *models.neighbour_scores(
                bench.embeddings[train],
                gain[train],
                bench.embeddings[valid],
                bench.embeddings[test],
                k=k,
            ),
        )

    # Which part of the prompt to embed, predicting the gain directly
    for name, x in features.items():
        model = models.lightgbm_model(x[train], gain[train], config)
        record(f"lightgbm, {name}", model.predict(x[valid]), model.predict(x[test]))

    # What to predict
    x = features["end"]
    wrong = models.lightgbm_model(
        x[train], 1 - bench.quality("cheap")[train], config, "cross_entropy"
    )
    record("target: cheap model is wrong", wrong.predict(x[valid]), wrong.predict(x[test]))
    improves = models.lightgbm_model(x[train], np.maximum(gain, 0)[train], config, "cross_entropy")
    record("target: strong model is better", improves.predict(x[valid]), improves.predict(x[test]))

    # Rank by gain per dollar instead of gain. Every scorer gets the same treatment, and a
    # scorer that knows nothing about quality ("cheapest first") shows what cost alone buys.
    extra = models.CostModel(questions[train], (bench.cost("strong") - bench.cost("cheap"))[train])
    price = {split: extra.predict(questions[rows]) for split, rows in (("v", valid), ("t", test))}
    record("per dollar: cheapest first, no quality model", 1 / price["v"], 1 / price["t"])
    for name in PER_DOLLAR:
        record(
            f"per dollar: {name}", scores_valid[name] / price["v"], scores_test[name] / price["t"]
        )

    # Does repairing the labels matter? Train on the recorded grades, judge on the repaired ones.
    strong, cheap = config["models"]["strong"], config["models"]["cheap"]
    recorded = (bench.table[f"recorded:{strong}"] - bench.table[f"recorded:{cheap}"]).to_numpy()
    noisy = models.lightgbm_model(x[train], recorded[train], config)
    record(
        "per dollar: lightgbm, end, trained on recorded labels",
        noisy.predict(x[valid]) / price["v"],
        noisy.predict(x[test]) / price["t"],
    )
    predicted = price["t"]

    samples = config["evaluation"]["bootstrap_samples"]
    print("\nTEST")
    held = route.take(test)
    for name, score in scores_test.items():
        on_test[name] = summarise(score, held, held, samples, seed)
        show(name, on_test[name])

    best_cost, best_quality = perfect_curve(held)
    actual = (bench.cost("strong") - bench.cost("cheap"))[test]
    output = {
        "reference": {
            "cheap": [held.keep_cost.mean(), held.keep_quality.mean()],
            "strong": [held.escalate_cost.mean(), held.escalate_quality.mean()],
            "perfect_max_quality": best_quality[-1],
            "perfect_cost_at_max": best_cost[np.argmax(best_quality)],
        },
        "cost_model_rank_correlation": float(
            np.corrcoef(predicted.argsort().argsort(), actual.argsort().argsort())[0, 1]
        ),
        "valid": on_valid,
        "test": on_test,
    }
    (ROOT / "results" / "question_router.json").write_text(
        json.dumps(output, indent=2, default=float)
    )
    np.savez(f"{config['data']['dir']}/question_scores_test.npz", **scores_test)
    print(output["reference"], output["cost_model_rank_correlation"])
    print("curve points", len(curve(scores_test["lightgbm, end"], held)[0]))


if __name__ == "__main__":
    main()
