"""Choose thresholds on validation prompts for several budgets, then apply them to test prompts.

This is the number that matters in production: a threshold is fixed in advance, so both the
cost and the quality on new traffic can drift from what was planned.
"""

import json

import numpy as np

from llm_router import two_stage
from llm_router.config import ROOT
from llm_router.evaluate import Bench, summarise
from llm_router.policy import bootstrap, curve, quality_at_cost

VARIANTS = {
    "with embedding": ("question only", "+ agreement with {second}"),
    "no embedding": ("question only, no embedding", "answer check, no embedding"),
}


def run(question_name: str, checked_name: str) -> dict:
    bench = Bench.load()
    config = bench.config
    scores = np.load(f"{config['data']['dir']}/cascade_scores.npz")
    second = config["models"]["second_opinion"]
    question, checked = scores[question_name], scores[checked_name.format(second=second)]
    cheap_quality, strong_quality = bench.quality("cheap"), bench.quality("strong")

    def part(split: str) -> tuple:
        rows = bench.index(split)
        costs = two_stage.Costs(
            *(bench.cost(r)[rows] for r in ("cheap", "second_opinion", "strong"))
        )
        return question[rows], checked[rows], cheap_quality[rows], strong_quality[rows], costs

    valid, test = part("valid"), part("test")
    rows = bench.index("test")
    strong_cost, strong_mean = bench.cost("strong")[rows].mean(), strong_quality[rows].mean()
    cheap_cost, cheap_mean = bench.cost("cheap")[rows].mean(), cheap_quality[rows].mean()
    route, cascade = (
        bench.route_outcomes().take(rows),
        bench.cascade_outcomes("second_opinion").take(rows),
    )
    single, always_check = curve(question[rows], route), curve(checked[rows], cascade)
    samples, seed = config["evaluation"]["bootstrap_samples"], config["seed"]

    points = []
    for share in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        limits = two_stage.fit(share * valid[4].strong.mean(), *valid)
        got = two_stage.apply(limits, *test)
        per_cost, per_quality = got.pop("per_prompt_cost"), got.pop("per_prompt_quality")
        low, high = bootstrap(
            lambda i, q=per_quality: q[i].mean() / test[3][i].mean(), len(rows), samples, seed
        )
        cost_low, cost_high = bootstrap(
            lambda i, c=per_cost: c[i].mean() / test[4].strong[i].mean(), len(rows), samples, seed
        )
        mix = (got["cost"] - cheap_cost) / (strong_cost - cheap_cost)
        points.append(
            {
                "planned_cost_share": share,
                "actual_cost_share": got["cost"] / strong_cost,
                "cost_low": cost_low,
                "cost_high": cost_high,
                "quality": got["quality"],
                "share_of_strong_quality": got["quality"] / strong_mean,
                "quality_low": low,
                "quality_high": high,
                "random_mix_quality": cheap_mean + mix * (strong_mean - cheap_mean),
                "question_only_quality": quality_at_cost(*single, got["cost"]),
                "always_check_quality": quality_at_cost(*always_check, got["cost"]),
                "thresholds": limits.as_dict(),
                **got,
            }
        )
        p = points[-1]
        print(
            {
                k: round(p[k], 3)
                for k in (
                    "planned_cost_share",
                    "actual_cost_share",
                    "quality",
                    "share_of_strong_quality",
                    "quality_low",
                    "quality_high",
                    "random_mix_quality",
                    "question_only_quality",
                    "always_check_quality",
                    "share_direct",
                    "share_unchecked",
                    "share_escalated",
                )
            },
            flush=True,
        )

    # Paired comparison: is the answer check really better, on the same resampled prompts?
    def difference(i: np.ndarray) -> float:
        r = route.take(i)
        return (
            summarise(checked[rows][i], cascade.take(i), r)["gain_captured"]
            - summarise(question[rows][i], r, r)["gain_captured"]
        )

    low, high = bootstrap(difference, len(rows), samples, seed)
    output = {
        "operating_points": points,
        "answer_check_minus_question_only": {
            "difference": difference(np.arange(len(rows))),
            "low": low,
            "high": high,
        },
    }
    print(output["answer_check_minus_question_only"])
    return output


def main() -> None:
    output = {name: run(*pair) for name, pair in VARIANTS.items()}
    (ROOT / "results" / "two_stage.json").write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
