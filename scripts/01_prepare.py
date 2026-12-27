"""Download the data, repair the labels, split it, and write the data report."""

import json
import logging
from pathlib import Path

import numpy as np

from llm_router.config import ROOT, load_config
from llm_router.data import MATHS_TASK, add_split, download, load_table

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
SMALL_MODELS = [
    "zero-one-ai/Yi-34B-Chat",
    "mistralai/mixtral-8x7b-chat",
    "mistralai/mistral-7b-chat",
    "WizardLM/WizardLM-13B-V1.2",
    "gpt-3.5-turbo-1106",
    "claude-instant-v1",
]


def main() -> None:
    config = load_config()
    strong, cheap = config["models"]["strong"], config["models"]["cheap"]
    bench, maths = download(config)
    table = add_split(load_table(bench, maths, [strong, *SMALL_MODELS]), config)
    Path(config["data"]["dir"]).mkdir(exist_ok=True)
    table.to_parquet(f"{config['data']['dir']}/table.parquet")

    is_maths = table["task"] == MATHS_TASK
    report = {
        "prompts": len(table),
        "tasks": int(table["task"].nunique()),
        "repeated_prompts": int(table["group"].duplicated().sum()),
        "missing_values": int(table.isna().sum().sum()),
        "split_sizes": table["split"].value_counts().to_dict(),
        "groups_in_more_than_one_split": int((table.groupby("group")["split"].nunique() > 1).sum()),
        "family_sizes": table["family"].value_counts().to_dict(),
        "maths_regrade": {},
        "models": {},
    }
    for model in [strong, *SMALL_MODELS]:
        recorded, fixed = table[f"recorded:{model}"], table[f"quality:{model}"]
        report["models"][model] = {
            "quality_recorded": round(recorded.mean(), 4),
            "quality_repaired": round(fixed.mean(), 4),
            "usd_per_1000_prompts": round(1000 * table[f"cost:{model}"].mean(), 4),
        }
        report["maths_regrade"][model] = {
            "recorded_mean": round(recorded[is_maths].mean(), 4),
            "repaired_mean": round(fixed[is_maths].mean(), 4),
            "correct_but_recorded_below_1": int(((fixed == 1) & (recorded < 1) & is_maths).sum()),
        }
    better = table[f"quality:{strong}"] > table[f"quality:{cheap}"]
    worse = table[f"quality:{strong}"] < table[f"quality:{cheap}"]
    report["strong_better_share"] = round(float(np.mean(better)), 4)
    report["cheap_better_share"] = round(float(np.mean(worse)), 4)
    (ROOT / "results" / "data_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
