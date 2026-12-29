"""Draw the README charts from the results files. No number is typed in by hand.

python scripts/13_figures.py               all of them
python scripts/13_figures.py same_money    only the named ones
"""

import json
import sys

import matplotlib
import numpy as np

from llm_router.config import ROOT
from llm_router.evaluate import Bench, perfect_curve
from llm_router.policy import curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.edgecolor": GRID,
        "axes.labelcolor": QUIET,
        "xtick.color": QUIET,
        "ytick.color": QUIET,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.titlepad": 14,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)
RESULTS = ROOT / "results"


def read(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def save(figure: plt.Figure, name: str) -> None:
    figure.savefig(RESULTS / "figures" / f"{name}.png")
    plt.close(figure)


def tested_once() -> dict:
    return read("models_of_2025/tests_against_the_result")


def models_of_2025() -> None:
    """The headline chart: every question tested once, by a router that never saw it."""
    found = tested_once()["every question counts the same"]
    plans = [found[p] for p in ("0.1", "0.15", "0.2", "0.25", "0.3", "0.4", "0.5", "0.6", "0.7")]
    cost = [p["cost share"][0] for p in plans]
    cheap = found["cheap alone costs"][0], found["cheap alone keeps"][0]
    figure, axis = plt.subplots(figsize=(8, 4.8))
    axis.fill_between(
        cost, [p["kept"][1] for p in plans], [p["kept"][2] for p in plans],
        color=BLUE, alpha=0.12, lw=0,
    )  # fmt: skip
    axis.plot([cheap[0], 1], [cheap[1], 1], ":", color=QUIET, lw=2)
    kind = [p["guessed kind"]["kept"][0] for p in plans]
    kept = [p["kept"][0] for p in plans]
    for values, colour in ((kind, ORANGE), (kept, BLUE)):
        axis.plot(cost, values, "-o", color=colour, lw=2, ms=8, mec="white")
    axis.plot(*cheap, "o", color=QUIET, ms=8, mec="white")
    axis.plot(1, 1, "o", color=QUIET, ms=8, mec="white")
    for text, spot, shift, align in (
        ("The router", (cost[-1], kept[-1]), (10, 0), "left"),
        ("A table that only guesses\nthe kind of question", (cost[-1], kind[-1]), (10, 0), "left"),
        ("Random mix", (0.5, cheap[1] + (0.5 - cheap[0]) / (1 - cheap[0]) * (1 - cheap[1])),
         (6, -16), "left"),
        ("Qwen3-235B alone", cheap, (8, -16), "left"),
        ("GPT-5 alone", (1, 1), (0, 16), "right"),
        ("95% interval", (cost[-2], plans[-2]["kept"][2]), (-6, 10), "right"),
    ):  # fmt: skip
        axis.annotate(
            text, spot, shift, textcoords="offset points", ha=align, va="center",
            color=QUIET if "interval" in text else INK, fontsize=9.5 if "interval" in text else 11,
        )  # fmt: skip
    best = found["0.25"]
    axis.annotate(
        f"{best['kept'][0]:.0%} of the quality\nat {best['cost share'][0]:.0%} of the cost",
        (best["cost share"][0], best["kept"][0]), (0.03, 1.045), color=INK, weight="bold",
        arrowprops={"arrowstyle": "-", "color": QUIET},
    )  # fmt: skip
    axis.set(
        xlim=(0, 1.02),
        ylim=(0.92, 1.09),
        xlabel="Cost, as a share of always using GPT-5",
        ylabel="Quality, as a share of GPT-5's",
        title="The router matches GPT-5's average quality at a quarter of its cost",
    )
    axis.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    save(figure, "models_of_2025")


def ranges(rows: list, title: str, xlabel: str, name: str, limits: tuple) -> None:
    """One dot and one line per row: (label, middle, low, high, colour)."""
    figure, axis = plt.subplots(figsize=(8, 0.55 * len(rows) + 1.3))
    y = np.arange(len(rows))[::-1]
    axis.axvline(1, color=QUIET, lw=1.5, ls=":")
    axis.text(1.002, len(rows) - 0.4, "GPT-5 for everything", color=QUIET, fontsize=9.5)
    for at, (_, middle, low, high, colour) in zip(y, rows, strict=True):
        axis.plot([low, high], [at, at], color=colour, lw=2, solid_capstyle="round")
        axis.plot(middle, at, "o", color=colour, ms=10, mec="white", mew=1.5)
        axis.text(high + 0.004, at, f"{middle:.1%}", va="center", color=INK)
    axis.set_yticks(y, [row[0] for row in rows], color=INK)
    axis.grid(axis="y", visible=False)
    axis.set(xlim=limits, ylim=(-0.6, len(rows) - 0.1), xlabel=xlabel, title=title)
    axis.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    save(figure, name)


def same_money() -> None:
    found = tested_once()["every question counts the same"]
    plan = found["0.25"]
    money = f"{plan['cost share'][0]:.0%}"
    rows = [
        ("Qwen3 alone, 2% of the cost", found["cheap alone keeps"], QUIET),
        ("Random mix", plan["random"]["kept"], QUIET),
        ("Guess the kind of question, use a table", plan["guessed kind"]["kept"], ORANGE),
        ("Router, first decision only", plan["question only"]["kept"], ORANGE),
        ("Router", plan["kept"], BLUE),
    ]
    ranges(
        [(label, *values, colour) for label, values, colour in rows],
        f"What each step adds, for {money} of GPT-5's cost",
        "Quality, as a share of GPT-5's (95% interval)",
        "same_money",
        (0.915, 1.035),
    )


def other_mixes() -> None:
    found = tested_once()["other mixes of the same benchmarks"]["median, and the middle 90%"]
    ranges(
        [
            (label, *found[key], colour)
            for label, key, colour in (
                ("Qwen3 alone", "cheap alone keeps", QUIET),
                ("Random mix, same money", "random mix keeps", QUIET),
                ("Router, 25% plan", "kept", BLUE),
            )
        ],
        "In 10,000 other mixes: always better than random, seldom equal to GPT-5",
        "Quality, as a share of GPT-5's (middle, and the range of 90% of the mixes)",
        "other_mixes",
        (0.75, 1.06),
    )


def learned_or_remembered() -> None:
    found = read("models_of_2025/learned_or_remembered")
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for axis, (leaves, used, title) in zip(
        axes,
        (
            (31, 400, "Large trees, as in the first version"),
            (7, 200, "Small trees, the version in use"),
        ),
        strict=True,
    ):
        lines = found[f"{leaves} leaves"]
        at = found["trees"].index(used)
        for name, colour in (("training questions", QUIET), ("validation questions", BLUE)):
            values = lines[name]
            axis.plot(found["trees"], values, "-o", color=colour, lw=2, ms=6, mec="white")
            axis.plot(used, values[at], "o", color=colour, ms=12, mec="white", mew=1.5)
            axis.annotate(
                f"{values[at]:.0%}", (used, values[at]), (0, 12), textcoords="offset points",
                ha="center", color=INK, weight="bold",
            )  # fmt: skip
            axis.annotate(
                "Questions it learned from" if colour == QUIET else "Questions it had not seen",
                (found["trees"][0], values[0]), (0, 38 if colour == QUIET else -18),
                textcoords="offset points", color=INK,
            )  # fmt: skip
        axis.set_xscale("log")
        axis.set_xticks(found["trees"], found["trees"])
        axis.minorticks_off()
        axis.set(ylim=(0, 0.85), xlabel=f"Number of trees, {leaves} leaves each", title=title)
    axes[0].set_ylabel("Share of the possible gain")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    figure.tight_layout()
    save(figure, "learned_or_remembered")


def calibration() -> None:
    table = read("models_of_2025/decisions")["calibration, promised and real gain in ten groups"]
    figure, axis = plt.subplots(figsize=(5.2, 4.8))
    ends = (-0.3, 0.36)
    axis.plot(ends, ends, ":", color=QUIET, lw=2)
    axis.plot(*zip(*table, strict=True), "o", color=BLUE, ms=10, mec="white", mew=1.5)
    axis.annotate(
        "Exactly as promised", (-0.2, -0.2), (12, -8), textcoords="offset points", color=QUIET
    )
    axis.annotate(
        "Each dot is a tenth\nof the questions", table[-1], (-16, 0), textcoords="offset points",
        ha="right", va="center", color=INK,
    )  # fmt: skip
    axis.set(
        xlim=ends,
        ylim=ends,
        xlabel="Right answers that GPT-5 would add, as promised",
        ylabel="Right answers that it did add",
        title="The router's promises are kept",
    )
    for side in (axis.xaxis, axis.yaxis):
        side.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    save(figure, "calibration")


def by_benchmark() -> None:
    names = {
        "simpleqa": "SimpleQA, facts",
        "mmlu-pro": "MMLU-Pro, exams",
        "arena-hard": "Arena-Hard, open requests",
        "livecodebench": "LiveCodeBench, code",
        "gpqa": "GPQA, science",
        "hle": "Humanity's Last Exam",
    }
    rows = tested_once()["plan 0.25 by benchmark"]
    figure, axis = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(names))[::-1]
    for key, label, colour, marker in (
        ("cheap", "Qwen3-235B alone", QUIET, "o"),
        ("router", "Router, 25% plan", BLUE, "o"),
        ("strong", "GPT-5 alone", ORANGE, "D"),
    ):
        x = [rows[n][key] for n in names]
        size = {"router": 12, "strong": 7}.get(key, 8)
        axis.plot(x, y, marker, color=colour, ms=size, mec="white", mew=1.5, label=label)
    for position, name in zip(y, names, strict=True):
        ends = [rows[name][k] for k in ("cheap", "router", "strong")]
        axis.plot([min(ends), max(ends)], [position] * 2, color=GRID, lw=3, zorder=0)
    axis.set_yticks(y, list(names.values()), color=INK)
    axis.grid(axis="y", visible=False)
    axis.set(
        xlim=(0, 1),
        ylim=(-0.6, len(names) - 0.4),
        xlabel="Share of answers that are right (Arena-Hard: a judge model's score)",
        title="Equal on average, not on every kind of question",
    )
    axis.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axis.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.2), ncols=3, labelcolor=INK
    )
    save(figure, "by_benchmark_2025")


def cost_quality() -> None:
    bench = Bench.load()
    rows = bench.index("test")
    scores = np.load(f"{bench.config['data']['dir']}/cascade_scores.npz")
    route = bench.route_outcomes().take(rows)
    check = bench.cascade_outcomes("second_opinion").take(rows)
    top_cost, top_quality = route.escalate_cost.mean(), route.escalate_quality.mean()
    figure, axis = plt.subplots(figsize=(8, 4.8))
    lines = [
        ("Perfect router", perfect_curve(route), QUIET, "--"),
        (
            "Answer check (final)",
            curve(scores["answer check, no embedding"][rows], check),
            BLUE,
            "-",
        ),
        ("Question only", curve(scores["question only"][rows], route), ORANGE, "-"),
    ]
    for name, (cost, quality), colour, style in lines:
        axis.plot(cost / top_cost, quality / top_quality, style, color=colour, lw=2, label=name)
    axis.plot(
        [route.keep_cost.mean() / top_cost, 1],
        [route.keep_quality.mean() / top_quality, 1],
        ":",
        color=QUIET,
        lw=2,
        label="Random mix",
    )
    points = read("two_stage")["no embedding"]["operating_points"]
    axis.errorbar(
        [p["actual_cost_share"] for p in points],
        [p["share_of_strong_quality"] for p in points],
        yerr=[
            [p["share_of_strong_quality"] - p["quality_low"] for p in points],
            [p["quality_high"] - p["share_of_strong_quality"] for p in points],
        ],
        fmt="o",
        color=BLUE,
        ms=8,
        mec="white",
        mew=1.5,
        elinewidth=1.5,
        label="Settings fixed in advance, 95% interval",
    )
    best = next(p for p in points if p["planned_cost_share"] == 0.4)
    quality, spend = best["share_of_strong_quality"], best["actual_cost_share"]
    axis.annotate(
        f"{quality:.0%} of the quality\nat {spend:.0%} of the cost",
        (spend, quality),
        (0.27, 0.998),
        color=INK,
        arrowprops={"arrowstyle": "-", "color": QUIET},
    )
    axis.set(
        xlim=(0, 1.02),
        ylim=(0.8, 1.07),
        xlabel="Cost, as a share of always using GPT-4",
        ylabel="Quality, as a share of GPT-4's",
        title="Checking the cheap answer beats deciding from the question alone",
    )
    axis.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axis.legend(frameon=False, loc="lower right", labelcolor=INK)
    save(figure, "cost_quality")


def where_gain_comes_from() -> None:
    question, check = read("question_router")["test"], read("answer_check")["test"]
    bars = [
        ("LightGBM, ranked by gain", question["lightgbm, end"]),
        (
            "Cheapest prompts first, no quality model",
            question["per dollar: cheapest first, no quality model"],
        ),
        ("LightGBM, ranked by gain per dollar", question["per dollar: lightgbm, end"]),
        ("+ features of the cheap reply", check["question + cheap reply"]),
        (
            "+ agreement with a second cheap model",
            check["+ agreement with mistralai/mistral-7b-chat"],
        ),
        ("Same, without the embedding model (final)", check["answer check, no embedding"]),
    ]
    figure, axis = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(bars))[::-1]
    values = np.array([r["gain_captured"] for _, r in bars])
    errors = np.array(
        [[r["gain_captured"] - r["gain_low"], r["gain_high"] - r["gain_captured"]] for _, r in bars]
    ).T
    axis.barh(y, values, height=0.6, color=BLUE)
    axis.errorbar(values, y, xerr=errors, fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
    for position, value, error in zip(y, values, errors[1], strict=True):
        axis.text(value + error + 0.008, position, f"{value:.0%}", va="center", color=INK)
    axis.set_yticks(y, [name for name, _ in bars], color=INK)
    axis.grid(axis="y", visible=False)
    axis.set(
        xlim=(0, 0.5),
        xlabel="Share of a perfect router's gain that is captured (95% interval)",
        title="Most of the first jump comes from cost, not from predicting errors",
    )
    axis.title.set_position((0, 1))
    axis.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    save(figure, "where_gain_comes_from")


def new_tasks() -> None:
    results = read("adapt")
    names = {
        "mmlu": "MMLU, exam questions",
        "hellaswag": "HellaSwag, sentence endings",
        "gsm8k": "GSM8K, maths",
    }
    figure, axis = plt.subplots(figsize=(8, 4.2))
    for (key, name), colour in zip(names.items(), (BLUE, ORANGE, AQUA), strict=True):
        sizes = [int(s) for s in results[key]]
        x = np.arange(len(sizes))
        mean = [results[key][str(s)]["mean"] for s in sizes]
        axis.fill_between(
            x,
            [results[key][str(s)]["low"] for s in sizes],
            [results[key][str(s)]["high"] for s in sizes],
            color=colour,
            alpha=0.12,
            lw=0,
        )
        axis.plot(x, mean, "-o", color=colour, lw=2, ms=8, mec="white", mew=1.5, label=name)
    axis.axhline(0, color=QUIET, lw=1)
    axis.text(5.05, 0.008, "random", color=QUIET, ha="right")
    axis.set_xticks(x, sizes)
    axis.set(
        xlabel="Graded examples of the new kind of question",
        ylabel="Gain captured",
        title="Two of three new kinds of question need examples before routing works",
    )
    axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axis.legend(frameon=False, loc="lower right", labelcolor=INK)
    save(figure, "new_tasks")


def price_gap() -> None:
    gaps = read("price_gap")["gaps"]
    figure, axis = plt.subplots(figsize=(8, 4))
    x = np.arange(len(gaps))
    for key, name, colour in (
        ("answer_check_95", "Answer check", BLUE),
        ("question_only_95", "Question only", ORANGE),
    ):
        y = [g[key] for g in gaps.values()]
        axis.plot(x, y, "-o", color=colour, lw=2, ms=8, mec="white", mew=1.5, label=name)
        axis.annotate(
            name, (x[-1], y[-1]), (10, 0), textcoords="offset points", va="center", color=INK
        )
    axis.set_xticks(x, [f"{g}x" for g in gaps])
    axis.set(
        ylim=(0, 1),
        xlim=(-0.2, len(gaps) - 0.1),
        xlabel="How many times more the strong model costs than the cheap one",
        ylabel="Cost to keep 95% of quality",
        title="Checking answers pays off once the strong model costs about 5 times more",
    )
    axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    save(figure, "price_gap")


CHARTS = (
    models_of_2025,
    same_money,
    other_mixes,
    learned_or_remembered,
    calibration,
    by_benchmark,
    cost_quality,
    where_gain_comes_from,
)
CHARTS += (new_tasks, price_gap)

if __name__ == "__main__":
    (RESULTS / "figures").mkdir(exist_ok=True)
    for chart in CHARTS:
        if chart.__name__ in sys.argv[1:] or not sys.argv[1:]:
            chart()
