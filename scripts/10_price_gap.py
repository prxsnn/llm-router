"""When is routing worth it at all? Change the strong model's price and measure again.

Quality stays fixed. Only the price gap between the strong and cheap model moves, which is
what happens when a provider cuts its prices.
"""

import json

import numpy as np

from llm_router.config import ROOT
from llm_router.evaluate import Bench
from llm_router.policy import Outcomes, cost_to_reach, curve

GAPS = [2, 3, 5, 10, 18, 30]


def main() -> None:
    bench = Bench.load()
    rows = bench.index("test")
    scores = np.load(f"{bench.config['data']['dir']}/cascade_scores.npz")
    question = scores["question only, no embedding"][rows]
    checked = scores["answer check, no embedding"][rows]
    cheap, second = bench.cost("cheap")[rows], bench.cost("second_opinion")[rows]
    q, s = bench.quality("cheap")[rows], bench.quality("strong")[rows]
    now = bench.cost("strong")[rows].mean() / cheap.mean()
    output = {"price_gap_in_data": now, "gaps": {}}
    for gap in GAPS:
        strong = bench.cost("strong")[rows] * gap / now
        paid = cheap + second
        row = {}
        for level in (0.95, 0.98):
            target = level * s.mean()
            row[f"question_only_{int(level * 100)}"] = (
                cost_to_reach(*curve(question, Outcomes(q, cheap, s, strong)), target)
                / strong.mean()
            )
            row[f"answer_check_{int(level * 100)}"] = (
                cost_to_reach(*curve(checked, Outcomes(q, paid, s, paid + strong)), target)
                / strong.mean()
            )
        output["gaps"][gap] = row
        print(gap, {k: round(float(v), 3) for k, v in row.items()})
    (ROOT / "results" / "price_gap.json").write_text(json.dumps(output, indent=2, default=float))


if __name__ == "__main__":
    main()
