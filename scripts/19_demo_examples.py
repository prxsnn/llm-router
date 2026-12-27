"""Pick recorded questions for the demo page, so that it works without any model calls.

Only test questions of MMLU-Pro and SimpleQA are used. Both allow it (MIT licence), while the
authors of GPQA and Humanity's Last Exam ask people not to publish their questions. The choice is
random within each kind of outcome. It shows every kind, mistakes included, so it is no fair sample.
"""

import json

import numpy as np

from llm_router.bundle import Router
from llm_router.config import ROOT, load_config
from llm_router.recent import PRICES, Data

OUT = ROOT / "src" / "llm_router" / "gateway" / "examples.json"
PLAN = str(load_config()["gateway"]["default_plan"])
MAX_QUESTION, MAX_REPLY = 700, 2500
SKIPPED = ["bombing", "killed", "murder", "cannibal", "arrested"]  # not on a demo page
# kind: (how many, sent to the strong model?, cheap right?, strong right?)
KINDS = {
    "The cheap answer was right": (3, False, 1, 1),
    "The strong model fixed it": (3, True, 0, 1),
    "The cheap model knew more": (2, False, 1, 0),
    "Mistake: a wrong answer was kept": (2, False, 0, 1),
    "Mistake: paid for nothing": (2, True, 0, 0),
}


def tokens(row, model: str) -> list[int]:
    """Tokens read and written. The table holds the second number and the cost."""
    read, write = PRICES[model]
    written = int(row[f"tokens:{model}"])
    return [round((row[f"cost:{model}"] * 1e6 - written * write) / read), written]


def shown(prompt: str) -> str:
    """The question with its options, without the instructions around it."""
    lines = prompt.strip().split("\n")
    if lines[0].startswith("Answer the following"):
        lines = lines[1:]
    if lines[-1].startswith("Let's think"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def main() -> None:
    data = Data.load()
    bench, table = data.bench, data.bench.table
    router = Router.load(ROOT / "models" / "2025")
    roles = {role: bench.config["models"][role] for role in ("cheap", "second_opinion", "strong")}
    short = (table["split"] == "test") & table["task"].isin(["mmlu-pro", "simpleqa"])
    short &= table["question"].str.len() <= MAX_QUESTION
    short &= ~table["question"].str.contains("|".join(SKIPPED))
    texts = ["prompt", *(f"reply:{model}" for model in roles.values())]
    for text in texts:  # short enough to read, and without formulas that the page can't show
        short &= (table[text].str.len() <= MAX_REPLY) & ~table[text].str.contains(r"[\\]")
    rows = np.random.default_rng(bench.config["seed"]).permutation(np.flatnonzero(short))
    left = {kind: how_many for kind, (how_many, *_) in KINDS.items()}
    chosen, used = [], {}
    for i in rows:
        row = table.iloc[i]
        quality = {role: row[f"quality:{model}"] for role, model in roles.items()}
        replies = {role: row[f"reply:{model}"] for role, model in roles.items()}
        sent = router.before(row["prompt"], PLAN).action == "strong"
        if not sent:
            after = router.after(row["prompt"], replies["cheap"], replies["second_opinion"], PLAN)
            sent = after.action == "strong"
        for kind, (_, *wanted) in KINDS.items():
            fits = [sent, quality["cheap"], quality["strong"]] == wanted
            # Both benchmarks for every kind.
            most = (KINDS[kind][0] + 1) // 2
            if fits and left[kind] and used.get((kind, row["task"]), 0) < most:
                left[kind] -= 1
                used[kind, row["task"]] = used.get((kind, row["task"]), 0) + 1
                chosen.append(
                    {
                        "id": row["id"].replace("/", "-"),
                        "kind": kind,
                        "source": {"mmlu-pro": "MMLU-Pro", "simpleqa": "SimpleQA"}[row["task"]],
                        "question": shown(row["prompt"]),
                        "prompt": row["prompt"],
                        "answers": {
                            role: {
                                "model": model,
                                "text": replies[role],
                                "right": bool(quality[role]),
                                "tokens": tokens(row, model),
                            }
                            for role, model in roles.items()
                        },
                    }
                )
        if not any(left.values()):
            break
    chosen.sort(key=lambda e: list(KINDS).index(e["kind"]))
    folder = ROOT / "results" / "models_of_2025"
    single = json.loads((folder / "test.json").read_text())["single models"]
    splits = json.loads((folder / "splits.json").read_text())["mean, lowest, highest"]
    plans = [str(plan) for plan in bench.config["recent"]["plans"]]
    price = {role: single[m]["dollars per 1,000 questions"] for role, m in roles.items()}
    summary = {
        "models": roles,
        "prices": {model: PRICES[model] for model in roles.values()},
        "cheap": {
            "cost": price["cheap"] / price["strong"],
            "kept": splits[plans[0]]["cheap alone keeps"][0],
        },
        # Averages of ten random splits, with the lowest and the highest one.
        "plans": {
            plan: {
                "cost": splits[plan]["cost share"][0],
                **dict(zip(("kept", "low", "high"), splits[plan]["kept"], strict=True)),
                "random": splits[plan]["random mix keeps"][0],
            }
            for plan in plans
        },
    }
    OUT.write_text(json.dumps({"test": summary, "examples": chosen}, indent=1, ensure_ascii=False))
    print(len(chosen), "examples,", OUT.stat().st_size // 1024, "KB")
    for e in chosen:
        print(e["kind"], "|", e["source"], "|", e["question"][:100].replace("\n", " "))


if __name__ == "__main__":
    main()
