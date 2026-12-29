"""Repeat the router test with models of 2025: GPT-5 is the strong model, Qwen3-235B the cheap one.

python scripts/17_models_of_2025.py choose      every choice, on training and validation data
python scripts/17_models_of_2025.py test        the chosen recipe, once, on the test questions
python scripts/17_models_of_2025.py splits      the same recipe on ten other random splits
python scripts/17_models_of_2025.py unseen      without a whole benchmark in training
python scripts/17_models_of_2025.py examples    how many graded questions it needs
python scripts/17_models_of_2025.py pairs       other pairs of models, with other price gaps
python scripts/17_models_of_2025.py hard_kinds  code and expert questions straight to GPT-5
python scripts/17_models_of_2025.py all_models  one of twelve models, chosen from the question
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from llm_router import two_stage
from llm_router.bundle import Router
from llm_router.config import ROOT, load_config
from llm_router.data import split_groups
from llm_router.evaluate import against_random, perfect_curve, summarise
from llm_router.kinds import GROUPS, Kinds
from llm_router.models import CostModel, TreeCostModel, lightgbm_model, task_average_scores
from llm_router.policy import bootstrap, curve, quality_at_cost
from llm_router.recent import CHEAP, FIRST, PRICES, ROUTER, SECOND, STRONG, Data, Trained

CONFIG = load_config()
CONFIG["lightgbm"] |= CONFIG["recent"]["lightgbm"]
FOLDER = f"{CONFIG['data']['dir']}/models_of_2025"
KEYS = ("cost share", "kept", "random mix keeps")
MORE = (*KEYS, "cheap alone keeps", "question only keeps")
BUDGETS = CONFIG["recent"]["plans"]


def plan(data: Data, both: tuple, budget: float, valid: np.ndarray) -> two_stage.Thresholds:
    return two_stage.fit(budget * data.bench.cost("strong")[valid].mean(), *data.part(both, valid))


def kept(got: dict, data: Data, rows: np.ndarray) -> tuple[float, float]:
    bench = data.bench
    return (
        got["cost"] / bench.cost("strong")[rows].mean(),
        got["quality"] / bench.quality("strong")[rows].mean(),
    )


def matching_plan(data: Data, both: tuple, valid: np.ndarray) -> tuple:
    """The smallest budget that reaches the strong model's quality on validation questions."""
    for budget in BUDGETS:
        limits = plan(data, both, budget, valid)
        if kept(two_stage.apply(limits, *data.part(both, valid)), data, valid)[1] >= 1:
            return budget, limits
    return budget, limits


def ends(data: Data, rows: np.ndarray) -> tuple:
    bench = data.bench
    return tuple((bench.quality(r)[rows], bench.cost(r)[rows]) for r in ("cheap", "strong"))


def choose() -> dict:
    data = Data.load()
    bench, table = data.bench, data.bench.table
    train, valid = bench.index("train"), bench.index("valid")
    seen = np.concatenate([train, valid])
    route = bench.route_outcomes()
    out = {
        "models on training and validation questions": {
            m: {
                "quality": table[f"quality:{m}"].iloc[seen].mean(),
                "dollars per 1,000 questions": 1000 * table[f"cost:{m}"].iloc[seen].mean(),
            }
            for m in [*PRICES, ROUTER]
        }
    }

    def tried(x: np.ndarray, price: np.ndarray, outcomes) -> dict:
        score = lightgbm_model(x[train], bench.gain[train], CONFIG).predict(x) / price
        return summarise(score[valid], outcomes.take(valid), route.take(valid))

    cost, asked = bench.cost("strong"), bench.questions
    prices = {
        "ridge, question": CostModel(asked[train], cost[train]).predict(asked),
        "trees, question": TreeCostModel(asked[train], cost[train], CONFIG).predict(asked),
        "trees, question and cheap answer": TreeCostModel(
            data.replied[train], cost[train], CONFIG
        ).predict(data.replied),
    }
    ranks = pd.DataFrame(prices).iloc[valid].assign(true=cost[valid]).corr("spearman")["true"]
    out["rank correlation of the predicted and the real bill"] = ranks.drop("true").to_dict()
    out["question only"] = {n: tried(asked, prices[n], route) for n in list(prices)[:2]}
    vectors = np.hstack([asked, np.load(f"{FOLDER}/embeddings_tail.npy")])
    out["question only"]["trees, with embedding"] = tried(vectors, prices["trees, question"], route)
    check = data.check_outcomes()
    out["with answer check"] = {n: tried(data.checked, prices[n], check) for n in prices}
    both = np.hstack([data.checked, vectors[:, asked.shape[1] :]])
    out["with answer check"]["trees, with embedding"] = tried(
        both, prices["trees, question and cheap answer"], check
    )

    def asked_for(ask: str, second: str = SECOND) -> dict:
        other = Data.load(STRONG, FIRST, second, ask=ask)
        price = prices["trees, question and cheap answer"]
        return tried(other.checked, price, other.check_outcomes())

    out["second opinion"] = {m: asked_for("multiple choice", m) for m in CHEAP[1:]}
    out["when to ask for it"] = {a: asked_for(a) for a in ("always", "never", "multiple choice")}
    both = Trained.fit(data, train).scores(data)
    out["smallest budget that matches the strong model"] = matching_plan(data, both, valid)[0]
    return out


def test() -> dict:
    data = Data.load()
    bench, table = data.bench, data.bench.table
    train, valid, rows = (bench.index(s) for s in ("train", "valid", "test"))
    both = Trained.fit(data, train).scores(data)
    budget, limits = matching_plan(data, both, valid)
    task = table["task"].to_numpy()
    pair = ends(data, rows)
    out = {"questions": len(rows), "chosen budget": budget, "plans": {}}
    route = bench.route_outcomes().take(rows)
    check = data.check_outcomes().take(rows)
    before, after = both[0][rows], both[1][rows]
    single = curve(before, route)
    for share in BUDGETS:
        got = two_stage.apply(plan(data, both, share, valid), *data.part(both, rows))
        row = against_random(got["per_prompt_quality"], got["per_prompt_cost"], *pair)
        row["question only keeps"] = quality_at_cost(*single, got["cost"]) / pair[1][0].mean()
        out["plans"][share] = row | {k: v for k, v in got.items() if k.startswith("share")}

    got = two_stage.apply(limits, *data.part(both, rows))
    strong_used = got["per_prompt_cost"] > bench.cost("cheap")[rows] + bench.cost(SECOND)[rows]
    out["chosen plan by benchmark"] = {
        name: {
            "questions": int(mine.sum()),
            "sent to the strong model": strong_used[mine].mean(),
            "cost share": got["per_prompt_cost"][mine].mean() / pair[1][1][mine].mean(),
            "cheap": pair[0][0][mine].mean(),
            "router": got["per_prompt_quality"][mine].mean(),
            "strong": pair[1][0][mine].mean(),
        }
        for name in dict.fromkeys(task)
        for mine in [task[rows] == name]
    }
    samples, seed = CONFIG["evaluation"]["bootstrap_samples"], CONFIG["seed"]
    names = task_average_scores(task[train], bench.gain[train], task)[0]
    names /= task_average_scores(task[train], bench.cost("strong")[train], task)[0]
    always = Data.load(ask="always")
    differ = 1 - always.checked[:, -1]
    out["share of the possible gain"] = {
        name: summarise(score, outcomes, route, samples, seed)
        for name, score, outcomes in (
            ("question only", before, route),
            ("answer check", after, check),
            ("name of the benchmark only", names[rows], route),
            (
                "send on when the two cheap answers differ",
                differ[rows],
                always.check_outcomes().take(rows),
            ),
        )
    }

    def difference(i: np.ndarray) -> float:
        r = route.take(i)
        first, second = (
            summarise(s[i], o.take(i), r) for s, o in ((before, route), (after, check))
        )
        return second["gain_captured"] - first["gain_captured"]

    out["answer check minus question only"] = [
        difference(np.arange(len(rows))),
        *bootstrap(difference, len(rows), samples, seed),
    ]
    best_cost, best_quality = perfect_curve(route)
    out["perfect router"] = {
        "quality": best_quality[-1],
        "cost share at the strong model's quality": best_cost[
            np.flatnonzero(best_quality >= pair[1][0].mean())[0]
        ]
        / pair[1][1].mean(),
    }
    out["single models"] = {
        m: {
            "quality": table[f"quality:{m}"].iloc[rows].mean(),
            "dollars per 1,000 questions": 1000 * table[f"cost:{m}"].iloc[rows].mean(),
        }
        for m in [*PRICES, ROUTER]
    }
    out["old router, trained on models of 2023"] = old_router(data, rows, pair)
    return out


def old_router(data: Data, rows: np.ndarray, pair: tuple) -> dict:
    """The first router as it was shipped: its own features, models and thresholds."""
    bench, router, out = data.bench, Router.load(ROOT / "models" / "2023"), {}
    prompts, first, second = (
        [texts[i] for i in rows]
        for texts in (bench.table["prompt"].tolist(), bench.reply("cheap"), bench.reply(SECOND))
    )
    before = np.array([router.before(p, "0.4").score for p in prompts])
    triples = zip(prompts, first, second, strict=True)
    after = np.array([router.after(*texts, "0.4").score for texts in triples])
    costs = two_stage.Costs(*(bench.cost(r)[rows] for r in ("cheap", "second_opinion", "strong")))
    for name, limits in router.plans.items():
        got = two_stage.apply(limits, before, after, pair[0][0], pair[1][0], costs)
        out[name] = against_random(got["per_prompt_quality"], got["per_prompt_cost"], *pair)
    return out


def one_split(seed: int) -> tuple[dict, pd.DataFrame]:
    data, row = Data.load(), {}
    bench, task = data.bench, data.bench.table["task"].to_numpy()
    bench.table = split_groups(bench.table, {**CONFIG, "seed": seed})
    parts = [bench.index(s) for s in ("train", "valid", "test")]
    for mix, some, budgets in (
        ("", parts, BUDGETS),
        (", without simpleqa", [p[task[p] != "simpleqa"] for p in parts], (0.1, 0.25, 0.5)),
    ):
        train, valid, rows = some
        both, pair = Trained.fit(data, train).scores(data), ends(data, rows)
        single = curve(both[0][rows], bench.route_outcomes().take(rows))
        for name, (budget, limits) in {
            "chosen on validation": matching_plan(data, both, valid),
            **{str(b): (b, plan(data, both, b, valid)) for b in budgets},
        }.items():
            got = two_stage.apply(limits, *data.part(both, rows))
            quality, cost = got["per_prompt_quality"], got["per_prompt_cost"]
            result = against_random(quality, cost, *pair, 100)
            strong = pair[1][0].mean()
            result["question only keeps"] = quality_at_cost(*single, got["cost"]) / strong
            result["cheap alone keeps"] = pair[0][0].mean() / strong
            row[name + mix] = {"budget": budget} | {k: result[k] for k in MORE}
            if name + mix == "0.25":
                columns = {"cheap": pair[0][0], "router": quality, "strong": pair[1][0]}
                columns |= {"router dollars": cost, "strong dollars": pair[1][1]}
                kinds = pd.DataFrame(columns).groupby(task[rows]).mean()
    return row, kinds


def splits() -> dict:
    with ProcessPoolExecutor(int(os.environ.get("ROUTER_PROCESSES", "1"))) as pool:
        found, kinds = zip(*pool.map(one_split, range(1, 11)), strict=True)
    by_kind = sum(kinds) / len(kinds)
    by_kind["cost share"] = by_kind.pop("router dollars") / by_kind.pop("strong dollars")
    return {
        "mean, lowest, highest": {
            n: {k: [f([r[n][k] for r in found]) for f in (np.mean, np.min, np.max)] for k in MORE}
            for n in found[0]
        },
        "plan 0.25 by benchmark, mean of the splits": by_kind.to_dict("index"),
        "splits": found,
    }


def hard_split(seed: int) -> tuple[dict, dict]:
    data = Data.load()
    bench = data.bench
    bench.table = split_groups(bench.table, {**CONFIG, "seed": seed})
    task = bench.table["task"].to_numpy()
    train, valid, rows = (bench.index(s) for s in ("train", "valid", "test"))
    both, pair = Trained.fit(data, train).scores(data), ends(data, rows)
    limits = plan(data, both, 0.25, valid)
    # The kind is guessed from the question alone, without the benchmark's instructions around it.
    kind = np.array([GROUPS.get(t, "other") for t in task])
    text = bench.table["question"].to_numpy()
    guess = Kinds.fit(text[train].tolist(), kind[train].tolist(), seed)
    found = np.full(len(text), "", dtype=object)
    for part in (valid, rows):
        found[part] = [guess.guess(question) for question in text[part]]

    def used(kinds: tuple, budget: float, part: np.ndarray) -> dict:
        chosen = limits if budget == 0.25 else plan(data, both, budget, valid)
        before = np.where(np.isin(found, kinds), np.inf, both[0])
        return two_stage.apply(chosen, *data.part((before, both[1]), part))

    out, by_kind = {}, {}
    for name, kinds in (("code", ("code",)), ("code and expert", ("code", "expert"))):
        cost = used(kinds, 0.25, valid)["cost"] / bench.cost("strong")[valid].mean()
        for label, got in {
            f"{name} straight to GPT-5": used(kinds, 0.25, rows),
            f"{name}: usual router for the same money": used((), cost, rows),
        }.items():
            quality, paid = got["per_prompt_quality"], got["per_prompt_cost"]
            result = against_random(quality, paid, *pair, 100)
            out[label] = {k: result[k] for k in KEYS}
            columns = {"router": quality, "strong": pair[1][0]}
            by_kind[label] = pd.DataFrame(columns).groupby(task[rows]).mean()
    for name in ("code", "expert"):
        real, said = kind[rows] == name, found[rows] == name
        out[f"guessing {name}"] = {
            "found": (real & said).sum() / real.sum(),
            "right": (real & said).sum() / said.sum(),
        }
    return out, by_kind


def hard_kinds() -> dict:
    """The router is weaker than GPT-5 on code and expert questions. This was known before the
    experiment, so nothing here is tuned: one rule, on the same ten splits as before."""
    with ProcessPoolExecutor(int(os.environ.get("ROUTER_PROCESSES", "1"))) as pool:
        found, kinds = zip(*pool.map(hard_split, range(1, 11)), strict=True)
    return {
        "mean, lowest, highest": {
            n: {k: [f([r[n][k] for r in found]) for f in (np.mean, np.min, np.max)] for k in v}
            for n, v in found[0].items()
        },
        "by benchmark, mean of the splits": {
            n: (sum(k[n] for k in kinds) / len(kinds)).to_dict("index") for n in kinds[0]
        },
    }


def unseen() -> dict:
    """Train and set the limits without one benchmark, then use the router on it."""
    data, out = Data.load(), {}
    task = data.bench.table["task"].to_numpy()
    train, valid, rows = (data.bench.index(s) for s in ("train", "valid", "test"))
    route = data.bench.route_outcomes()
    check = data.check_outcomes()
    for name in ("simpleqa", "mmlu-pro", "hle", "livecodebench", "arena-hard"):
        target, row = rows[task[rows] == name], {}
        for setting, known in (
            ("seen", np.ones(len(task), bool)),
            ("never seen", task != name),
        ):
            both = Trained.fit(data, train[known[train]]).scores(data)
            limits = plan(data, both, 0.25, valid[known[valid]])
            got = two_stage.apply(limits, *data.part(both, target))
            row[setting] = against_random(
                got["per_prompt_quality"], got["per_prompt_cost"], *ends(data, target)
            )
            row[setting]["share of the possible gain"] = summarise(
                both[1][target], check.take(target), route.take(target), 200, CONFIG["seed"]
            )
        out[name] = row
        print(
            name,
            {
                s: [round(r[k], 3) for k in ("cost share", "kept", "random mix keeps")]
                for s, r in row.items()
            },
            flush=True,
        )
    return out


def mixes() -> dict:
    """The benchmarks' sizes are arbitrary. What if one kind of question is missing altogether?"""
    data, out = Data.load(), {}
    task = data.bench.table["task"].to_numpy()
    train, valid, rows = (data.bench.index(s) for s in ("train", "valid", "test"))
    for name in ("simpleqa", "mmlu-pro", "hle", "livecodebench"):
        some = [part[task[part] != name] for part in (train, valid, rows)]
        both = Trained.fit(data, some[0]).scores(data)
        out[f"without {name}"] = {}
        for budget in (0.1, 0.25, 0.5):
            got = two_stage.apply(plan(data, both, budget, some[1]), *data.part(both, some[2]))
            pair = ends(data, some[2])
            result = against_random(got["per_prompt_quality"], got["per_prompt_cost"], *pair)
            result["cheap alone keeps"] = pair[0][0].mean() / pair[1][0].mean()
            out[f"without {name}"][budget] = result
            print(name, budget, {k: round(result[k], 3) for k in MORE[:4]}, flush=True)
    return out


def examples() -> dict:
    """How many graded questions does it take? Three quarters train, one quarter sets the limits."""
    data, out = Data.load(), {}
    bench, rows = data.bench, data.bench.index("test")
    graded = np.concatenate([bench.index("train"), bench.index("valid")])
    for size in (250, 500, 1000, 2000, 4000, len(graded)):
        found = []
        for seed in range(10):
            some = np.random.default_rng(seed).permutation(graded)[:size]
            train, valid = some[: size * 3 // 4], some[size * 3 // 4 :]
            both = Trained.fit(data, train).scores(data)
            got = two_stage.apply(plan(data, both, 0.25, valid), *data.part(both, rows))
            result = against_random(
                got["per_prompt_quality"], got["per_prompt_cost"], *ends(data, rows), 100
            )
            found.append([result[k] for k in KEYS])
        found = np.array(found)
        out[size] = {k: found[:, i].mean() for i, k in enumerate(KEYS)} | {
            "kept, lowest and highest": [found[:, 1].min(), found[:, 1].max()],
            "cost share, lowest and highest": [found[:, 0].min(), found[:, 0].max()],
            "dollars for the strong model's answers": bench.cost("strong")[graded].mean() * size,
        }
        print(size, {k: np.round(v, 3).tolist() for k, v in out[size].items()}, flush=True)
    return out


def all_models() -> dict:
    """Instead of a pair with a check: pick one of twelve models from the question alone."""
    data = Data.load()
    bench, table = data.bench, data.bench.table
    train, valid, rows = (bench.index(s) for s in ("train", "valid", "test"))
    x = np.hstack([bench.questions, np.load(f"{FOLDER}/embeddings_tail.npy")])
    quality = table[[f"quality:{m}" for m in PRICES]].to_numpy()
    cost = table[[f"cost:{m}" for m in PRICES]].to_numpy()
    likely = np.array([lightgbm_model(x[train], q[train], CONFIG).predict(x) for q in quality.T]).T
    bill = np.array([TreeCostModel(x[train], c[train], CONFIG).predict(x) for c in cost.T]).T
    out, full = {}, bench.cost("strong")

    def pick(price: float, some: np.ndarray) -> tuple:
        best = (likely[some] - price * bill[some]).argmax(1)
        return quality[some, best], cost[some, best], best

    for budget in (0.1, 0.25, 0.5):
        # The lowest price per dollar whose choices stay inside the budget on validation questions.
        tried = [(p, *pick(p, valid)[:2]) for p in np.geomspace(0.01, 1000, 200)]
        fits = [t for t in tried if t[2].mean() <= budget * full[valid].mean()]
        price = max(fits, key=lambda t: t[1].mean())[0]
        q, c, best = pick(price, rows)
        out[budget] = against_random(q, c, *ends(data, rows))
        names = pd.Series(np.array(list(PRICES))[best]).value_counts(normalize=True)
        out[budget]["models used"] = names.head(5).to_dict()
    return out


def pairs() -> dict:
    out = {}
    for strong, cheap, second in (
        ("gpt-5", FIRST, SECOND),
        ("gemini-2.5-pro", FIRST, SECOND),
        ("gpt-5", "deepseek-v3.1-terminus", "deepseek-v3-0324"),
        ("gpt-5", "kimi-k2-0905", SECOND),
        ("gpt-5", "gpt-5-chat", SECOND),
        ("gemini-2.5-pro", "gemini-2.5-flash", SECOND),
        ("gpt-5", "gemini-2.5-flash", SECOND),
    ):
        data = Data.load(strong, cheap, second)
        bench = data.bench
        train, valid, rows = (bench.index(s) for s in ("train", "valid", "test"))
        both = Trained.fit(data, train).scores(data)
        entry = {
            "price gap": bench.cost("strong")[train].mean() / bench.cost("cheap")[train].mean()
        }
        entry["cheap alone keeps"] = (
            bench.quality("cheap")[rows].mean() / bench.quality("strong")[rows].mean()
        )
        for budget in (0.25, 0.5):
            try:
                limits = plan(data, both, budget, valid)
            except ValueError:  # the cheap model alone costs more
                continue
            got = two_stage.apply(limits, *data.part(both, rows))
            entry[budget] = against_random(
                got["per_prompt_quality"], got["per_prompt_cost"], *ends(data, rows)
            )
        out[f"{strong} and {cheap}"] = entry
        print(
            strong,
            cheap,
            round(entry["price gap"], 1),
            {
                b: [round(entry[b][k], 3) for k in ("cost share", "kept", "random mix keeps")]
                for b in (0.25, 0.5)
                if b in entry
            },
            flush=True,
        )
    return out


if __name__ == "__main__":
    folder = ROOT / "results" / "models_of_2025"
    folder.mkdir(exist_ok=True)
    result = globals()[sys.argv[1]]()
    text = json.dumps(result, indent=2, default=lambda v: round(float(v), 6))
    (folder / f"{sys.argv[1]}.json").write_text(text)
    if sys.argv[1] in ("choose", "test"):
        print(text)
