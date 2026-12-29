"""Does the idea still hold with models of 2026? Ask a current pair the same kind of questions.

    python scripts/14_models_of_2026.py ask openai/gpt-oss-20b
    python scripts/14_models_of_2026.py ask openai/gpt-oss-20b again    a second try, to compare
    python scripts/14_models_of_2026.py ask openai/gpt-oss-120b
    python scripts/14_models_of_2026.py ask qwen/qwen3.8-27b
    python scripts/14_models_of_2026.py report

The small model is the cheap one, and the large one of the same family is the strong one. A second
try of the small model stands in for the second opinion. The third model only shows if it
deserves to be the strong one, as in the gateway's first settings.

Half of the questions are test prompts of RouterBench, half come from MMLU-Pro, which is harder.
Ten questions share a request to stay inside Groq's free 100 requests a day. Replies are saved, so
the script can stop at the limit and continue later.
"""

import json
import os
import re
import sys
import time

import httpx
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from llm_router.answers import agreement, final_answer
from llm_router.bundle import Router
from llm_router.config import ROOT, load_config
from llm_router.evaluate import against_random

SAVED = ROOT / "data" / "models_of_2026"
RESULT = ROOT / "results" / "models_of_2026.json"
CHEAP, STRONG, OTHER = "openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"
AGAIN = f"{CHEAP}_again"
FAMILIES = ["mmlu", "hellaswag", "gsm8k", "arc-challenge", "winogrande"]
EACH, BATCH = 200, 10
URL = os.environ.get("ROUTER_BASE_URL", "https://api.groq.com/openai/v1")
SYSTEM = """You get {n} separate tasks. Solve each one on its own. Reply with one line for each \
task and nothing else: the number of the task, a colon, and only the final answer (a letter or \
a number).
1: C
2: 42"""


def routerbench() -> pd.DataFrame:
    """Test prompts with a known right answer: the answer of a model that was graded as right."""
    table = pd.read_parquet(ROOT / "data" / "table.parquet")
    table = table[(table["split"] == "test") & table["family"].isin(FAMILIES)]
    models = [c.split(":", 1)[1] for c in table if c.startswith("quality:")]
    right = []
    for row in table.to_dict("records"):
        found = [
            final_answer(row["prompt"], row[f"reply:{m}"])
            for m in models
            if row[f"quality:{m}"] == 1
        ]
        right.append(max(set(found), key=found.count) if found else "")
    table = table.assign(right=right)
    table = table[table["right"].str.fullmatch(r"[A-J]|-?[\d.]+")]
    picked = table.groupby("family").sample(EACH // len(FAMILIES), random_state=42)
    return picked[["id", "family", "prompt", "right"]]


def mmlu_pro() -> pd.DataFrame:
    path = hf_hub_download(
        "TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", repo_type="dataset"
    )
    rows = []
    for q in pd.read_parquet(path).sample(EACH, random_state=42).to_dict("records"):
        options = "\n".join(f"{'ABCDEFGHIJ'[i]}) {o}" for i, o in enumerate(q["options"]))
        prompt = (
            "Please answer with the letter of the correct answer.\n\n"
            f"{q['question']}\n{options}\nPrint only a single choice without explanation. Answer:"
        )
        rows.append((f"mmlu-pro-{q['question_id']}", "mmlu-pro", prompt, q["answer"]))
    return pd.DataFrame(rows, columns=["id", "family", "prompt", "right"])


def questions() -> pd.DataFrame:
    path = SAVED / "questions.parquet"
    if not path.exists():
        SAVED.mkdir(parents=True, exist_ok=True)
        table = pd.concat([routerbench(), mmlu_pro()]).sample(frac=1, random_state=42)
        table.to_parquet(path, index=False)
    return pd.read_parquet(path)


def ask(model: str, again: bool) -> None:
    table = questions()
    path = SAVED / f"{model.replace('/', '_')}{'_again' if again else ''}.jsonl"
    done = {json.loads(line)["start"] for line in path.open()} if path.exists() else set()
    for start in range(0, len(table), BATCH):
        if start in done:
            continue
        prompts = table["prompt"].iloc[start : start + BATCH].tolist()
        body = {
            "model": model,
            "temperature": 1 if again else 0,
            "max_tokens": 4000,
            "messages": [
                {"role": "system", "content": SYSTEM.format(n=len(prompts))},
                {
                    "role": "user",
                    "content": "\n\n".join(f"### Task {i}\n{p}" for i, p in enumerate(prompts, 1)),
                },
            ],
        }
        if model != OTHER:  # with this setting it thinks until its room is used up
            body["reasoning_effort"] = "low"
        for _ in range(6):
            reply = httpx.post(
                f"{URL}/chat/completions",
                json=body,
                timeout=90,
                headers={"Authorization": f"Bearer {os.environ.get('MODEL_API_KEY', 'none')}"},
            )
            if reply.status_code != 429:
                break
            wait = float(reply.headers.get("retry-after", 30))
            if wait > 900:
                sys.exit("The daily limit is reached. Run this again later.")
            time.sleep(wait + 1)
        reply.raise_for_status()
        data = reply.json()
        text = data["choices"][0]["message"]["content"] or ""
        found = {int(n): a.strip() for n, a in re.findall(r"^\s*(\d+):(.*)$", text, re.M)}
        row = {
            "start": start,
            "replies": [found.get(i, "") for i in range(1, len(prompts) + 1)],
            "usage": {k: data["usage"][k] for k in ("prompt_tokens", "completion_tokens")},
        }
        with path.open("a") as out:
            out.write(json.dumps(row) + "\n")
        print(start, len(found), row["usage"], flush=True)


def replies(name: str, count: int) -> tuple[list[str], np.ndarray]:
    """The saved replies, and the tokens of each question (its share of the request)."""
    texts, tokens = [""] * count, np.full((count, 2), np.nan)
    for line in (SAVED / f"{name.replace('/', '_')}.jsonl").open():
        row = json.loads(line)
        rows = slice(row["start"], row["start"] + len(row["replies"]))
        texts[rows] = row["replies"]
        usage = row["usage"]
        tokens[rows] = np.array([usage["prompt_tokens"], usage["completion_tokens"]]) / len(
            row["replies"]
        )
    return texts, tokens


def report() -> None:
    table = questions()
    prompts, right = table["prompt"].tolist(), table["right"].tolist()
    prices = load_config()["gateway"]["prices"]
    texts, good, paid, output = {}, {}, {}, {}
    for model in (CHEAP, AGAIN, STRONG, OTHER):
        if not (SAVED / f"{model.replace('/', '_')}.jsonl").exists():
            continue
        texts[model], tokens = replies(model, len(table))
        triples = zip(prompts, texts[model], right, strict=True)
        good[model] = np.array([float(final_answer(p, t) == r) for p, t, r in triples])
        paid[model] = tokens @ np.array(prices[model.removesuffix("_again")]) / 1e6
        output[model] = tokens[:, 1]
    asked = ~np.isnan(sum(paid.values()))  # only questions that every model has answered
    pairs = list(zip(prompts, texts[CHEAP], texts[AGAIN], strict=True))
    differ = np.array([agreement(p, a, b) for p, a, b in pairs]) < 1
    scores, second = {}, {}
    for year in ("2023", "2025"):
        router = Router.load(ROOT / "models" / year)
        second[year] = np.array([router.asks_second(p) for p in prompts])
        scores[year] = [
            np.array([router.before(p, "0.4").score for p in prompts]),
            np.array([router.after(*pair, "0.4").score for pair in pairs]),
        ]
    every = np.ones(len(prompts), bool)

    hard = (table["family"] == "mmlu-pro").to_numpy()
    out = {"prices per million tokens": prices}
    for name, part in (("routerbench", ~hard), ("mmlu-pro", hard), ("all", np.ones_like(hard))):
        rows = np.flatnonzero(asked & part)
        cheap, apart = good[CHEAP][rows], differ[rows]
        out[name] = {
            "questions": len(rows),
            "quality": {m: good[m][rows].mean() for m in good},
            "dollars per 1,000 questions": {m: paid[m][rows].mean() * 1000 for m in paid},
            "output tokens per question": {m: output[m][rows].mean() for m in output},
            "cheap quality when the two agree": cheap[~apart].mean(),
            "cheap quality when they differ": cheap[apart].mean(),
            # Two cheap answers cost 2 / gap of a strong one. The questions sent on cost extra.
            "price gap at which the check starts to pay": 2 / (1 - apart.mean()),
        }
        for top in (m for m in (STRONG, OTHER) if m in good):
            strong, gap = good[top][rows], paid[top][rows].mean() / paid[CHEAP][rows].mean()

            def policy(sent, checked, asked=every, rows=rows, top=top):
                """Each question gets a cheap answer, unless it goes to the strong model at once.
                `asked` says for which questions the check pays for a second opinion."""
                quality = np.where(sent, good[top][rows], good[CHEAP][rows])
                first = np.where(sent & ~checked, 0, paid[CHEAP][rows])
                first = first + checked * asked[rows] * paid[AGAIN][rows]
                pair = [(good[m][rows], paid[m][rows]) for m in (CHEAP, top)]
                share = {"sent to the strong model": sent.mean(), "checked": checked.mean()}
                return share | against_random(quality, first + sent * paid[top][rows], *pair)

            always, never = np.ones(len(rows), bool), np.zeros(len(rows), bool)
            entry = out[name][f"{top} as the strong model"] = {
                "price gap for each question": gap,
                "strong right, cheap wrong": int(((strong == 1) & (cheap == 0)).sum()),
                "cheap right, strong wrong": int(((strong == 0) & (cheap == 1)).sum()),
                "cheap alone": policy(never, never),
                "send on when the two differ": policy(apart, always),
            }
            for year, (before, after) in scores.items():
                trained = entry[f"router trained on models of {year}"] = {}
                for kind, score, checked in (
                    ("after the cheap answers", after, always),
                    ("from the question alone", before, never),
                ):
                    # As many questions as the simple rule sends on, the highest scores first.
                    sent = np.zeros(len(rows), bool)
                    sent[np.argsort(-score[rows], kind="stable")[: apart.sum()]] = True
                    trained[kind] = policy(sent, checked, second[year])
                # What the gateway would really do: its plans for this price gap.
                served = Router.load(ROOT / "models" / year)
                trained["plans for a gap of"] = served.use_price_gap(gap)
                for plan, limits in served.plans.items():
                    direct = before[rows] >= limits.direct
                    checked = ~direct & (before[rows] > limits.skip)
                    sent = direct | (checked & (after[rows] >= limits.escalate))
                    trained[f"plan {plan}"] = policy(sent, checked, second[year])
    RESULT.write_text(json.dumps(out, indent=2, default=lambda v: round(float(v), 6)))
    print(RESULT.read_text())


if __name__ == "__main__":
    if sys.argv[1] == "ask":
        ask(sys.argv[2], "again" in sys.argv[3:])
    else:
        report()
