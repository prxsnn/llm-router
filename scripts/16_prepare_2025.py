"""Download LLMRouterBench (1.3 GB), check it, group near-twins, and split it.

A question is kept only if every model that the experiment uses has a finished answer to it. Some
recorded calls failed ("failed to generate"), and a failed call says nothing about the model.
"""

import json
import logging
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from llm_router.config import ROOT, load_config
from llm_router.data import split_groups
from llm_router.recent import PRICES, REPLIES, ROUTER, read_archive, twin_groups

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
USED = [*REPLIES, "gemini-2.5-pro"]


def main() -> None:
    config = load_config()
    settings, folder = config["recent"], Path(config["data"]["dir"]) / "models_of_2025"
    archive = hf_hub_download(
        settings["repo"],
        settings["file"],
        repo_type="dataset",
        revision=settings["revision"],
        local_dir=folder,
    )
    everything = read_archive(Path(archive))
    failed = {m: int((everything[f"tokens:{m}"] == 0).sum()) for m in [*PRICES, ROUTER]}
    finished = (everything[[f"tokens:{m}" for m in USED]] > 0).all(axis=1)
    table = everything[finished].reset_index(drop=True)
    table["group"] = twin_groups(
        table["task"].tolist(), table["question"].tolist(), settings["twins_above"]
    )
    table = split_groups(table, config)
    table.to_parquet(folder / "table.parquet")

    groups = table.groupby("group").size()
    report = {
        "questions": len(everything),
        "calls that failed, by model": failed,
        "questions kept": len(table),
        "kept by dataset": table["task"].value_counts().to_dict(),
        "questions with a near-twin": int(groups[groups > 1].sum()),
        "largest group of near-twins": int(groups.max()),
        "groups in more than one split": int((table.groupby("group")["split"].nunique() > 1).sum()),
        "split sizes": table["split"].value_counts().to_dict(),
        "split sizes by dataset": pd.crosstab(table["task"], table["split"]).to_dict("index"),
        "empty replies": {m: int((table[f"reply:{m}"].str.strip() == "").sum()) for m in REPLIES},
    }
    (ROOT / "results" / "data_report_2025.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
