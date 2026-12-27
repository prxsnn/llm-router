"""Where does the final router still go wrong? Uses the 40% plan on test prompts."""

import json

import numpy as np
import pandas as pd

from llm_router import two_stage
from llm_router.config import ROOT
from llm_router.evaluate import Bench
from llm_router.features import agreement_column

PLAN = 0.4


def main() -> None:
    bench = Bench.load()
    scores = np.load(f"{bench.config['data']['dir']}/cascade_scores.npz")
    before, after = scores["question only, no embedding"], scores["answer check, no embedding"]

    def part(rows: np.ndarray) -> tuple:
        roles = ("cheap", "second_opinion", "strong")
        costs = two_stage.Costs(*(bench.cost(role)[rows] for role in roles))
        return (
            before[rows],
            after[rows],
            bench.quality("cheap")[rows],
            bench.quality("strong")[rows],
            costs,
        )

    valid, test = bench.index("valid"), bench.index("test")
    limits = two_stage.fit(PLAN * bench.cost("strong")[valid].mean(), *part(valid))
    question, checked, cheap, strong, costs = part(test)
    direct = question >= limits.direct
    escalated = ~direct & (question > limits.skip) & (checked >= limits.escalate)
    used = direct | escalated
    gain = strong - cheap
    table = bench.table.iloc[test]
    prompts = table["prompt"].tolist()
    agree = agreement_column(
        prompts,
        table[f"reply:{bench.config['models']['cheap']}"].tolist(),
        table[f"reply:{bench.config['models']['second_opinion']}"].tolist(),
    )[:, 0]
    frame = pd.DataFrame(
        {
            "family": table["family"].to_numpy(),
            "used_strong": used,
            "gain": gain,
            "missed": ~used & (gain > 0),
            "wasted": used & (gain == 0),
            "harmful": used & (gain < 0),
            "useful": used & (gain > 0),
            "extra_cost": np.where(used, costs.strong, 0.0),
            "agree": agree,
        }
    )
    by_family = frame.groupby("family").agg(
        prompts=("gain", "size"),
        sent_to_strong=("used_strong", "mean"),
        useful=("useful", "mean"),
        missed=("missed", "mean"),
        wasted=("wasted", "mean"),
        harmful=("harmful", "mean"),
    )
    by_family["cost_share"] = (
        frame.groupby("family")["extra_cost"].sum() / frame["extra_cost"].sum()
    )
    missed = frame[frame["missed"]]
    summary = {
        "overall": {k: float(frame[k].mean()) for k in ("useful", "missed", "wasted", "harmful")},
        "missed_where_answers_agree": float((missed["agree"] == 1).mean()),
        "mean_strong_cost_missed_usd": float(costs.strong[frame["missed"]].mean()),
        "mean_strong_cost_useful_usd": float(costs.strong[frame["useful"]].mean()),
        "by_family": by_family.round(4).to_dict("index"),
    }
    (ROOT / "results" / "error_analysis.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "by_family"}, indent=2))
    print(by_family.round(3).sort_values("prompts", ascending=False).to_string())

    # 100 mistakes for labelling by hand: 50 missed and 50 wasted.
    chosen = pd.concat(
        [
            frame[frame[kind]].sample(50, random_state=bench.config["seed"]).assign(mistake=kind)
            for kind in ("missed", "wasted")
        ]
    )
    picked = table.iloc[chosen.index]
    pd.DataFrame(
        {
            "id": picked["id"].to_numpy(),
            "family": chosen["family"].to_numpy(),
            "mistake": chosen["mistake"].to_numpy(),
            "cause": "",
            "notes": "",
        }
    ).to_csv(ROOT / "docs" / "mistakes_to_label.csv", index=False)


if __name__ == "__main__":
    main()
