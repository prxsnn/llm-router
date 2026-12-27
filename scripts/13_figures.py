"""Draw the README charts from the results files. No number is typed in by hand."""

import json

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


def models_of_2025() -> None:
    """The headline chart: the average of ten random splits, not the one split that went best."""
    found = read("models_of_2025/splits")["mean, lowest, highest"]
    plans = [
        found[p] for p in sorted((p for p in found if p.replace(".", "").isdigit()), key=float)
    ]
    cost = [p["cost share"][0] for p in plans]
    single = read("models_of_2025/test")["single models"]
    dollars = [single[m]["dollars per 1,000 questions"] for m in ("qwen3-235b-a22b-2507", "gpt-5")]
    cheap = (dollars[0] / dollars[1], plans[0]["cheap alone keeps"][0])
    figure, axis = plt.subplots(figsize=(8, 4.8))
    axis.fill_between(
        cost, [p["kept"][1] for p in plans], [p["kept"][2] for p in plans],
        color=BLUE, alpha=0.12, lw=0,
    )  # fmt: skip
    axis.plot([cheap[0], 1], [cheap[1], 1], ":", color=QUIET, lw=2)
    for key, colour in (("question only keeps", ORANGE), ("kept", BLUE)):
        axis.plot(cost, [p[key][0] for p in plans], "-o", color=colour, lw=2, ms=8, mec="white")
    axis.plot(*cheap, "o", color=QUIET, ms=8, mec="white")
    axis.plot(1, 1, "o", color=QUIET, ms=8, mec="white")
    wide = plans[-2]
    for text, spot, shift, align in (
        ("Answer check (final)", (cost[-1], plans[-1]["kept"][0]), (10, 0), "left"),
        ("Question only", (cost[-1], plans[-1]["question only keeps"][0]), (10, -4), "left"),
        ("Random mix", (0.5, cheap[1] + (0.5 - cheap[0]) / (1 - cheap[0]) * (1 - cheap[1])),
         (6, -16), "left"),
        ("Qwen3-235B alone", cheap, (8, -16), "left"),
        ("GPT-5 alone", (1, 1), (0, -20), "right"),
        ("lowest and highest\nof ten splits", (wide["cost share"][0], wide["kept"][2]),
         (-6, 10), "right"),
    ):  # fmt: skip
        axis.annotate(
            text, spot, shift, textcoords="offset points", ha=align, va="center",
            color=QUIET if "lowest" in text else INK, fontsize=9.5 if "lowest" in text else 11,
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


def by_benchmark() -> None:
    names = {
        "simpleqa": "SimpleQA, facts",
        "mmlu-pro": "MMLU-Pro, exams",
        "arena-hard": "Arena-Hard, open requests",
        "livecodebench": "LiveCodeBench, code",
        "gpqa": "GPQA, science",
        "hle": "Humanity's Last Exam",
    }
    rows = read("models_of_2025/splits")["plan 0.25 by benchmark, mean of the splits"]
    figure, axis = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(names))[::-1]
    for key, label, colour, marker in (
        ("cheap", "Qwen3-235B alone", QUIET, "o"),
        ("strong", "GPT-5 alone", ORANGE, "D"),
        ("router", "Router, 25% plan", BLUE, "o"),
    ):
        x = [rows[n][key] for n in names]
        size = 10 if key == "router" else 8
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


if __name__ == "__main__":
    (RESULTS / "figures").mkdir(exist_ok=True)
    models_of_2025()
    by_benchmark()
    cost_quality()
    where_gain_comes_from()
    new_tasks()
    price_gap()
