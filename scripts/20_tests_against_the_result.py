"""Try to break the headline on models of 2025, the way a sceptical reader would.

python scripts/20_tests_against_the_result.py run       five folds, four times (about 4 minutes)
python scripts/20_tests_against_the_result.py report    the tables, from what `run` saved
python scripts/20_tests_against_the_result.py failed    other rules for calls that failed
python scripts/20_tests_against_the_result.py learned   do the trees learn, or remember?
python scripts/20_tests_against_the_result.py copies    near-twins that sit in two benchmarks
python scripts/20_tests_against_the_result.py judge     the facts graded without a judge model
python scripts/20_tests_against_the_result.py decisions what single decisions do: harm, precision,
                                                        recall, calibration

Ten random splits share many test questions, so their lowest and highest value are no confidence
interval. Here every question is tested once per round, by a router that never saw it or a
near-twin of it. That router also chose its settings and its limits without it (nested
cross-validation). The interval comes from drawing whole groups of twins again.

Each rival gets exactly the money that the router spent on the same questions:
  random            the same share of questions, drawn at random
  question only     decision 1 alone, no cheap answer needed
  benchmark's name  a table with one average gain and one average bill per benchmark, nothing else.
                    Real requests carry no such name, so this rival knows more than it should
  guessed kind      the same table, but the benchmark is guessed from the words of the question
  kind and bill     the guessed kind's average gain, divided by the question's predicted bill
These follow limits of their own, for the same planned cost:
  bare question     the router without the instructions that a benchmark puts around a question
  always asking     the router that asks the second cheap model every time
  first recipe      always asking, with the larger trees that were used at first
"""

import json
import os
import re
import sys
import tarfile
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from llm_router import two_stage
from llm_router.config import ROOT, load_config
from llm_router.evaluate import summarise
from llm_router.kinds import Kinds
from llm_router.models import TreeCostModel, lightgbm_model
from llm_router.recent import (
    FIRST,
    REPLIES,
    SECOND,
    STRONG,
    Data,
    Trained,
    read_archive,
    twin_groups,
)

CONFIG = load_config()
FOLDER = Path(CONFIG["data"]["dir"]) / "models_of_2025"
RESULTS = ROOT / "results" / "models_of_2025"
SAVED = FOLDER / "tested_once.npz"
FOLDS, ROUNDS, DRAWS = 5, 4, 2000
PLANS = [*CONFIG["recent"]["plans"], 0.8, 0.9]
MAIN = 0.25
# Both are part of the recipe, so every fold chooses them again without its test questions. The
# first trees were taken over from the 2023 data, which has three times as many questions.
ASK = ("always", "never", "multiple choice")
TREES = (
    {},
    {"n_estimators": 200},
    {"n_estimators": 100},
    {"num_leaves": 15},
    {"num_leaves": 7},
    {"num_leaves": 7, "n_estimators": 200},
    {"min_child_samples": 200},
)
OWN_LIMITS = ("bare question", "always asking", "first recipe")
SAME_MONEY = ("random", "question only", "benchmark's name", "guessed kind", "kind and bill")


def folds(table: pd.DataFrame, seed: int) -> np.ndarray:
    """A fold per question, at random within each benchmark. Twins stay together."""
    rng, fold = np.random.default_rng(seed), {}
    for _, rows in table.drop_duplicates("group").groupby("task", sort=True):
        order = rng.permutation(rows["group"].to_numpy())
        fold.update({g: i % FOLDS for i, g in enumerate(order)})
    return table["group"].map(fold).to_numpy()


def spend(score: np.ndarray, extra: np.ndarray, money: float) -> np.ndarray:
    """The share of each question sent to the strong model when `money` is spent on the highest
    scores first. Questions with equal scores share what is left."""
    levels, place = np.unique(-score, return_inverse=True)
    bill = np.bincount(place, extra)
    before = np.concatenate([[0], np.cumsum(bill)[:-1]])
    return np.clip((money - before) / np.maximum(bill, 1e-12), 0, 1)[place]


def with_trees(changes: dict) -> dict:
    return {**CONFIG, "lightgbm": {**CONFIG["lightgbm"], **changes}}


def choose(versions: dict[str, Data], fold: np.ndarray, k: int) -> tuple[str, dict]:
    """The recipe that captures most of the possible gain on the four folds that are not `k`, each
    one scored by trees that were trained on the other three."""
    points = np.zeros((len(ASK), len(TREES)))
    bench = versions["always"].bench
    cost, route = bench.cost("strong"), bench.route_outcomes()
    for inner in set(range(FOLDS)) - {k}:
        rows, train = np.flatnonzero(fold == inner), np.flatnonzero((fold != inner) & (fold != k))
        for j, trees in enumerate(TREES):
            config, known = with_trees(trees), versions["always"].replied
            bill = TreeCostModel(known[train], cost[train], config).predict(known[rows])
            for i, ask in enumerate(ASK):
                x, check = versions[ask].checked, versions[ask].check_outcomes()
                gain = lightgbm_model(x[train], bench.gain[train], config).predict(x[rows])
                row = summarise(gain / bill, check.take(rows), route.take(rows))
                points[i, j] += row["gain_captured"]
    i, j = np.unravel_index(points.argmax(), points.shape)
    return ASK[i], TREES[j]


def one_fold(job: tuple[int, int]) -> dict:
    """Every router's cost and quality on the questions of one fold."""
    seed, k = job
    versions = {ask: Data.load(ask=ask) for ask in ASK}
    bench, table = versions["always"].bench, versions["always"].bench.table
    task, fold = table["task"].to_numpy(), folds(table, seed)
    test, valid = np.flatnonzero(fold == k), np.flatnonzero(fold == (k + 1) % FOLDS)
    train = np.flatnonzero(~np.isin(fold, [k, (k + 1) % FOLDS]))
    cheap, strong = ([bench.quality(r), bench.cost(r)] for r in ("cheap", "strong"))
    ask, trees = choose(versions, fold, k)
    bare = Data.of(table.assign(prompt=table["question"]), ask=ask)
    trained = Trained.fit(versions[ask], train, with_trees(trees))
    own = {
        "router": (versions[ask], trained.scores(versions[ask])),
        **{
            name: (data, Trained.fit(data, train, with_trees(size)).scores(data))
            for name, data, size in (
                ("bare question", bare, trees),
                ("always asking", versions["always"], trees),
                ("first recipe", versions["always"], TREES[0]),
            )
        },
    }

    average = pd.DataFrame({"kind": task, "gain": bench.gain, "bill": strong[1]}).iloc[train]
    average = average.groupby("kind").mean()
    text = table["question"].to_numpy()
    guess = Kinds.fit(text[train].tolist(), task[train].tolist(), seed)
    guessed = np.array([guess.guess(q) for q in text[test]])
    worth = average["gain"] / average["bill"]
    bill = trained.price[0].predict(bench.questions[test])
    rivals = {
        "random": np.zeros(len(test)),
        "question only": own["router"][1][0][test],
        "benchmark's name": worth[task[test]].to_numpy(),
        "guessed kind": worth[guessed].to_numpy(),
        "kind and bill": average["gain"][guessed].to_numpy() / bill,
    }
    # Validation questions drawn again so that every benchmark counts the same.
    rng = np.random.default_rng([seed, k])
    equal = np.concatenate([rng.choice(valid[task[valid] == t], 400) for t in np.unique(task)])
    one = np.ones(len(test))
    same = (1 / pd.Series(task).value_counts())[task[test]].to_numpy()

    def limits(name: str, budget: float, rows: np.ndarray) -> two_stage.Thresholds:
        data, both = own[name]
        return two_stage.fit(budget * strong[1][rows].mean(), *data.part(both, rows))

    def use(name: str, budget: float, known: np.ndarray, rows: np.ndarray) -> dict:
        data, both = own[name]
        return two_stage.apply(limits(name, budget, known), *data.part(both, rows))

    out = {"rows": test, "right kind": guessed == task[test], "recipe": f"{ask}, {trees}"}
    extra = strong[1][test] - cheap[1][test]
    for budget in PLANS:
        for mix, known, weight in (("", valid, one), (", equal weights", equal, same)):
            for name in own:
                got = use(name, budget, known, test)
                out[f"{name}{mix}|{budget}"] = got["per_prompt_quality"], got["per_prompt_cost"]
            money = (weight * (out[f"router{mix}|{budget}"][1] - cheap[1][test])).sum()
            for name, score in rivals.items():
                sent = spend(score, weight * extra, money)
                out[f"{name}{mix}|{budget}"] = tuple(
                    c[test] + sent * (s[test] - c[test]) for c, s in zip(cheap, strong, strict=True)
                )
    # The plan chosen as a user would: the cheapest that matches on validation questions.
    for budget in PLANS:
        matches = use("router", budget, valid, valid)["quality"] >= strong[0][valid].mean()
        if matches or budget == PLANS[-1]:
            out["plan chosen on validation|0"] = out[f"router|{budget}"]
            out["chosen"] = budget
            break
    return out


def run() -> None:
    jobs = [(seed, k) for seed in range(ROUNDS) for k in range(FOLDS)]
    with ProcessPoolExecutor(int(os.environ.get("ROUTER_PROCESSES", "4"))) as pool:
        found = list(pool.map(one_fold, jobs))
    count = sum(len(f["rows"]) for f in found) // ROUNDS
    keep = {}
    for name in (n for n in found[0] if "|" in n):
        total = np.zeros((2, count))
        for f in found:
            total[:, f["rows"]] += np.array(f[name])
        keep[name] = total / ROUNDS
    keep["right kind"] = np.array([np.mean(f["right kind"]) for f in found])
    for name in ("chosen", "recipe"):
        keep[name] = np.array([f[name] for f in found])
    np.savez_compressed(SAVED, **keep)


class Weights:
    """How often each question counts: once, and in every new draw of whole groups of twins."""

    def __init__(self, table: pd.DataFrame, equal: bool = False):
        rng = np.random.default_rng(CONFIG["seed"])
        group, first = table["group"].to_numpy(), table.drop_duplicates("group")
        drawn = np.zeros((DRAWS, group.max() + 1), dtype=np.float32)
        for _, rows in first.groupby("task", sort=True):
            g = rows["group"].to_numpy()
            drawn[:, g] = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), DRAWS)
        self.once, self.every = np.ones(len(table), dtype=np.float32), drawn[:, group]
        if equal:
            task = table["task"].to_numpy()
            for t in np.unique(task):
                self.once[task == t] = 1 / (task == t).sum()
                self.every[:, task == t] /= self.every[:, task == t].sum(1, keepdims=True)

    def ratio(self, top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
        """The ratio of the two sums, first as measured and then in every draw."""
        once = (self.once @ top) / (self.once @ bottom)
        return np.append(once, (self.every @ top) / (self.every @ bottom))


def interval(values: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in (values[0], *np.percentile(values[1:], [2.5, 97.5]))]


def report() -> None:
    bench = Data.load().bench
    table, saved = bench.table, np.load(SAVED)
    task = table["task"].to_numpy()
    cheap, strong = ((bench.quality(r), bench.cost(r)) for r in ("cheap", "strong"))
    out = {"questions": len(table), "rounds of five folds": ROUNDS, "values": "mean, 95% interval"}
    for title, mix in (
        ("every question counts the same", ""),
        ("every benchmark counts the same", ", equal weights"),
    ):
        weights = Weights(table, equal=bool(mix))
        part = {
            "cheap alone keeps": interval(weights.ratio(cheap[0], strong[0])),
            "cheap alone costs": interval(weights.ratio(cheap[1], strong[1])),
        }
        for budget in PLANS:
            quality, cost = saved[f"router{mix}|{budget}"]
            kept = weights.ratio(quality, strong[0])
            row = {"cost share": interval(weights.ratio(cost, strong[1])), "kept": interval(kept)}
            for name in (*SAME_MONEY, *OWN_LIMITS):
                q, c = saved[f"{name}{mix}|{budget}"]
                rival = weights.ratio(q, strong[0])
                row[name] = {"kept": interval(rival), "router better by": interval(kept - rival)}
                if name in OWN_LIMITS:
                    row[name]["cost share"] = interval(weights.ratio(c, strong[1]))[0]
            part[str(budget)] = row
        if not mix:
            quality, cost = saved["plan chosen on validation|0"]
            part["plan chosen on validation"] = {
                "cost share": interval(weights.ratio(cost, strong[1])),
                "kept": interval(weights.ratio(quality, strong[0])),
                "plans chosen": pd.Series(saved["chosen"]).value_counts().to_dict(),
            }
        out[title] = part

    router = saved[f"router|{MAIN}"]
    columns = {"cheap": cheap[0], "router": router[0], "strong": strong[0]}
    columns |= {"low": cheap[1], "spent": router[1], "full": strong[1]}
    kinds = pd.DataFrame(columns).groupby(task)
    rows = kinds.mean()
    sent = (rows["spent"] - rows["low"]) / (rows["full"] - rows["low"])
    rows["random, same money"] = rows["cheap"] + sent * (rows["strong"] - rows["cheap"])
    rows["cost share"] = rows["spent"] / rows["full"]
    rows = rows.drop(columns=["low", "spent", "full"])
    out[f"plan {MAIN} by benchmark"] = rows.assign(questions=kinds.size()).round(4).to_dict("index")
    out["recipe chosen, by fold"] = pd.Series(saved["recipe"]).value_counts().to_dict()
    out["benchmark guessed right from the words"] = round(float(saved["right kind"].mean()), 4)
    out["other mixes of the same benchmarks"] = mixes(task, router, cheap, strong)
    out["price of one more right answer, in dollars"] = prices(saved, cheap, strong)
    out["single models"] = {
        m.removeprefix("quality:"): {
            "right": round(float(table[m].mean()), 4),
            "right, every benchmark the same": round(
                float(table.groupby("task")[m].mean().mean()), 4
            ),
            "dollars per 1,000 questions": round(
                1000 * float(table[m.replace("quality", "cost")].mean()), 2
            ),
        }
        for m in table
        if m.startswith("quality:")
    }
    text = json.dumps(out, indent=2)
    (RESULTS / "tests_against_the_result.json").write_text(text)
    print(text)


def mixes(task: np.ndarray, router: tuple, cheap: tuple, strong: tuple) -> dict:
    """The benchmarks' sizes are an accident. Draw 10,000 other mixes, and keep the limits that
    were set for the original one, as happens to a user whose traffic differs from the test."""
    names = np.unique(task)
    share = np.random.default_rng(CONFIG["seed"]).dirichlet(np.ones(len(names)), 10_000)

    def mean(values: np.ndarray) -> np.ndarray:
        return share @ np.array([values[task == t].mean() for t in names])

    (quality, cost), (weak, low), (best, full) = (
        (mean(q), mean(c)) for q, c in (router, cheap, strong)
    )
    kept, at_random = quality / best, (weak + (cost - low) / (full - low) * (best - weak)) / best
    spread = {
        "cost share": cost / full,
        "kept": kept,
        "cheap alone keeps": weak / best,
        "random mix keeps": at_random,
        "router better than random by": kept - at_random,
    }
    return {
        "median, and the middle 90%": {
            k: np.percentile(v, [50, 5, 95]).round(4).tolist() for k, v in spread.items()
        },
        "share where the router beats random": float((kept > at_random).mean()),
        "share where it keeps all of the strong model's quality": float((kept >= 1).mean()),
        "share where it keeps 95%": float((kept >= 0.95).mean()),
    }


def prices(saved, cheap: tuple, strong: tuple) -> dict:
    """What a step up costs per additional right answer. Below that value the cheaper way wins."""

    def step(a: tuple, b: tuple) -> float:
        return round(float((b[1] - a[1]).sum() / (b[0] - a[0]).sum()), 4)

    ways = {"cheap alone": cheap} | {
        f"{p} plan": saved[f"router|{p}"] for p in (0.1, 0.25, 0.4, 0.5)
    }
    names = list(ways)
    steps = {f"{a} to {b}": step(ways[a], ways[b]) for a, b in zip(names, names[1:], strict=False)}
    steps[f"cheap alone to {MAIN} plan"] = step(cheap, ways[f"{MAIN} plan"])
    steps["cheap alone to always strong"] = step(cheap, strong)
    return {
        "steps": steps,
        "per 1,000 questions": {
            name: {
                "right answers": round(1000 * float(q.mean()), 1),
                "dollars": round(1000 * float(c.mean()), 2),
            }
            for name, (q, c) in (ways | {"always strong": strong}).items()
        },
    }


def failed() -> None:
    """Does the result depend on which failed calls were taken out? One round of five folds with
    the final recipe, on three versions of the table."""
    everything = read_archive(FOLDER / "bench-release.tar.gz")
    out = {}
    for name, models in (
        ("out if one of eight models failed (used elsewhere)", [*REPLIES, "gemini-2.5-pro"]),
        ("out only if one of the router's three models failed", [STRONG, FIRST, SECOND]),
        ("nothing out, a failed call counts as a wrong answer", []),
    ):
        done = (everything[[f"tokens:{m}" for m in models]] > 0).all(axis=1)
        table = everything[done].reset_index(drop=True)
        group = twin_groups(
            table["task"].tolist(), table["question"].tolist(), CONFIG["recent"]["twins_above"]
        )
        data = Data.of(table.assign(group=group))
        bench, fold = data.bench, folds(data.bench.table, 0)
        sums = np.zeros(6)
        for k in range(FOLDS):
            test, valid = np.flatnonzero(fold == k), np.flatnonzero(fold == (k + 1) % FOLDS)
            train = np.flatnonzero(~np.isin(fold, [k, (k + 1) % FOLDS]))
            scores = Trained.fit(data, train).scores(data)
            budget = MAIN * bench.cost("strong")[valid].mean()
            limits = two_stage.fit(budget, *data.part(scores, valid))
            got = two_stage.apply(limits, *data.part(scores, test))
            sums += [
                got["per_prompt_quality"].sum(),
                got["per_prompt_cost"].sum(),
                *(
                    f(r)[test].sum()
                    for r in ("cheap", "strong")
                    for f in (bench.quality, bench.cost)
                ),
            ]
        quality, cost, weak, low, best, full = sums
        out[name] = {
            "questions": len(table),
            "cost share": round(cost / full, 4),
            "kept": round(quality / best, 4),
            "random mix keeps": round(
                (weak + (cost - low) / (full - low) * (best - weak)) / best, 4
            ),
            "cheap alone keeps": round(weak / best, 4),
        }
        print(name, out[name], flush=True)
    (RESULTS / "failed_calls.json").write_text(json.dumps(out, indent=2))


def learned() -> None:
    """The same trees, scored on the questions they were trained on and on validation questions.
    A gap that grows while validation falls is memory. The test part is not used."""
    data = Data.load()
    bench, x = data.bench, data.checked
    cost, outcomes = bench.cost("strong"), data.check_outcomes()
    train, valid = bench.index("train"), bench.index("valid")
    bill = TreeCostModel(data.replied[train], cost[train], with_trees(TREES[5]))
    counts = [25, 50, 100, 200, 400, 800]
    out = {"trees": counts}
    for leaves in (7, 31):
        config = with_trees({"num_leaves": leaves, "n_estimators": counts[-1]})
        model = lightgbm_model(x[train], bench.gain[train], config)
        out[f"{leaves} leaves"] = {
            name: [
                summarise(
                    model.predict(x[rows], num_iteration=n) / bill.predict(data.replied[rows]),
                    outcomes.take(rows),
                    bench.route_outcomes().take(rows),
                )["gain_captured"]
                for n in counts
            ]
            for name, rows in (("training questions", train), ("validation questions", valid))
        }
    text = json.dumps(out, indent=2)
    (RESULTS / "learned_or_remembered.json").write_text(text)
    print(text)


def copies() -> None:
    """The splits keep near-twins of one benchmark together. How many sit in two benchmarks?"""
    table = pd.read_parquet(FOLDER / "table.parquet", columns=["task", "question"])
    inside = twin_groups(["all"] * len(table), table["question"], CONFIG["recent"]["twins_above"])
    several = table.groupby(inside)["task"].nunique() > 1
    rows = np.isin(inside, several.index[several])
    out = {
        "questions": len(table),
        "groups of near-twins across benchmarks": int(several.sum()),
        "questions in them": int(rows.sum()),
    }
    (RESULTS / "copies_between_benchmarks.json").write_text(json.dumps(out, indent=2))
    print(out)


def plain(text: str) -> str:
    """Lower case, no accents, no punctuation, one space around every word."""
    text = unicodedata.normalize("NFKD", text).lower().replace(",", "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    words = (w.strip(".") for w in re.sub(r"[^a-z0-9.]+", " ", text).split())
    return f" {' '.join(w for w in words if w)} "


def judge() -> None:
    """A model graded the answers to SimpleQA, 38% of all questions. Here is a grade without one:
    does the answer contain the text of the known answer? It is stricter, because it misses other
    ways to write the same, but it can't prefer a model's style."""
    found = {}
    with tarfile.open(FOLDER / "bench-release.tar.gz", "r|gz") as archive:
        for member in archive:
            model = member.name.split("/")[-2] if member.name.endswith(".json") else ""
            if "simpleqa/test" in member.name and model in (FIRST, STRONG):
                records = json.load(archive.extractfile(member))["records"]
                found[model] = {
                    f"simpleqa/{r['index']}": plain(str(r["ground_truth"]))
                    in plain(r["raw_output"])
                    for r in records
                }
                if len(found) == 2:
                    break
    bench = Data.load().bench
    table, (quality, cost) = bench.table, np.load(SAVED)[f"router|{MAIN}"]
    facts = (table["task"] == "simpleqa").to_numpy()
    judged = {m: bench.quality(r).copy() for m, r in ((FIRST, "cheap"), (STRONG, "strong"))}
    text = {m: q.copy() for m, q in judged.items()}
    for m, q in text.items():
        q[facts] = [found[m][i] for i in table["id"][facts]]
    # In how many of the rounds a question went to the strong model shows in its bill.
    sent = np.round(ROUNDS * np.clip(cost / bench.cost("strong"), 0, 1)) / ROUNDS
    routed = quality.copy()
    routed[facts] = ((1 - sent) * text[FIRST] + sent * text[STRONG])[facts]
    share = (cost - bench.cost("cheap")).sum() / (bench.cost("strong") - bench.cost("cheap")).sum()
    mixed = (1 - share) * text[FIRST].mean() + share * text[STRONG].mean()
    out = {
        "facts, right": {
            name: {m: round(float(q[m][facts].mean()), 4) for m in q}
            for name, q in (("by the judge", judged), ("by the text", text))
        },
        "the judge accepts an answer that contains the known one": {
            m: round(float(judged[m][facts & (text[m] == 1)].mean()), 4) for m in text
        },
        "router's facts from the judge, from its saved score and from its bill": [
            round(float(quality[facts].mean()), 4),
            round(float(((1 - sent) * judged[FIRST] + sent * judged[STRONG])[facts].mean()), 4),
        ],
        "all questions, facts graded by the text": {
            "router keeps": round(float(routed.mean() / text[STRONG].mean()), 4),
            "random mix keeps": round(float(mixed / text[STRONG].mean()), 4),
            "cheap alone keeps": round(float(text[FIRST].mean() / text[STRONG].mean()), 4),
        },
    }
    (RESULTS / "facts_without_a_judge.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def decisions() -> None:
    """The average can hide answers that got worse. One round of five folds with the final recipe,
    and what happened to each question."""
    data = Data.load()
    bench, fold = data.bench, folds(data.bench.table, 0)
    size, strong = len(fold), bench.cost("strong")
    promised, worth = np.zeros(size), np.zeros(size)  # points of quality, and points per dollar
    sent = {budget: np.zeros(size, dtype=bool) for budget in (0.1, MAIN, 0.5)}
    for k in range(FOLDS):
        test, valid = np.flatnonzero(fold == k), np.flatnonzero(fold == (k + 1) % FOLDS)
        train = np.flatnonzero(~np.isin(fold, [k, (k + 1) % FOLDS]))
        trained = Trained.fit(data, train)
        scores = trained.scores(data)
        promised[test], worth[test] = trained.gain[1].predict(data.checked[test]), scores[1][test]
        for budget, send in sent.items():
            limits = two_stage.fit(budget * strong[valid].mean(), *data.part(scores, valid))
            got = two_stage.apply(limits, *data.part(scores, test))
            # The strong model's bill is a part of the cost exactly if the question was sent.
            send[test] = got["per_prompt_cost"] >= strong[test]
    gain, task = bench.gain, bench.table["task"].to_numpy()
    better, worse = gain > 0, gain < 0

    def share(mask: np.ndarray) -> float:
        return round(float(mask.mean()), 4)

    out = {
        "questions": size,
        "the strong model is": {
            "better": share(better),
            "equal": share(gain == 0),
            "worse": share(worse),
        },
        "area under the ROC curve for 'the strong model is better'": {
            "by the promised gain": round(float(roc_auc_score(better, promised)), 3),
            "by the gain per dollar": round(float(roc_auc_score(better, worth)), 3),
        },
        "never sending is right for this share of the questions": share(~better),
        "plans": {},
    }
    for budget, send in sent.items():
        found, right = share(better[send]), share(send[better])
        out["plans"][str(budget)] = {
            "sent": share(send),
            "precision, sent questions where the strong model is better": found,
            "recall, questions where it is better that were sent": right,
            "F1": round(2 * found * right / (found + right), 4),
            "accuracy of sending only where it is better": share(send == better),
            "sent for nothing, equal quality": share(send & (gain == 0)),
            "sent and made worse": share(send & worse),
            "compared with the strong model alone": {
                "answer worse": share(~send & better),
                "answer better": share(~send & worse),
            },
            "answer worse than the strong model's, by benchmark": {
                t: share((~send & better)[task == t]) for t in np.unique(task)
            },
        }
    # Ten groups of equal size, from the smallest promise to the largest.
    groups = np.array_split(np.argsort(promised, kind="stable"), 10)
    table = [[round(float(v[g].mean()), 3) for v in (promised, gain)] for g in groups]
    out["calibration, promised and real gain in ten groups"] = table
    out["mean difference of the ten groups"] = round(
        float(np.mean([abs(a - b) for a, b in table])), 3
    )
    (RESULTS / "decisions.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    {
        "run": run,
        "report": report,
        "failed": failed,
        "learned": learned,
        "copies": copies,
        "judge": judge,
        "decisions": decisions,
    }[sys.argv[1]]()
