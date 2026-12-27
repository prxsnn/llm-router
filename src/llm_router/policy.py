"""Turn a risk score into a cost against quality curve. This is the core of the project.

A policy gives every prompt a score: higher means "more worth sending to the strong model".
Moving the threshold from high to low sends more prompts to the strong model, and each
position gives one (cost, quality) point. The whole curve matters, because the right
threshold is a business decision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_trapezoid = getattr(np, "trapezoid", None) or np.trapz


@dataclass(frozen=True)
class Outcomes:
    """What happens to each prompt under each choice.

    keep_*      we return the cheap model's answer
    escalate_*  we return the strong model's answer, including any cheap call already paid for
    """

    keep_quality: np.ndarray
    keep_cost: np.ndarray
    escalate_quality: np.ndarray
    escalate_cost: np.ndarray

    def take(self, index: np.ndarray) -> Outcomes:
        return Outcomes(
            self.keep_quality[index],
            self.keep_cost[index],
            self.escalate_quality[index],
            self.escalate_cost[index],
        )


def curve(score: np.ndarray, outcomes: Outcomes) -> tuple[np.ndarray, np.ndarray]:
    """Mean cost and mean quality as prompts are escalated one by one, riskiest first.

    Equal scores are put in a random but repeatable order. Keeping them in file order would
    favour whichever benchmark happens to come first in the data.
    """
    shuffled = np.random.default_rng(0).permutation(len(score))
    order = shuffled[np.argsort(-score[shuffled], kind="stable")]
    extra_quality = (outcomes.escalate_quality - outcomes.keep_quality)[order]
    extra_cost = (outcomes.escalate_cost - outcomes.keep_cost)[order]
    n = len(order)
    quality = outcomes.keep_quality.mean() + np.concatenate([[0.0], np.cumsum(extra_quality)]) / n
    cost = outcomes.keep_cost.mean() + np.concatenate([[0.0], np.cumsum(extra_cost)]) / n
    return cost, quality


def quality_at_cost(cost: np.ndarray, quality: np.ndarray, budget: float) -> float:
    """Quality reached when the mean cost per prompt is `budget`. NaN if out of reach."""
    if budget < cost[0] or budget > cost[-1]:
        return float("nan")
    return float(np.interp(budget, cost, quality))


def cost_to_reach(cost: np.ndarray, quality: np.ndarray, target: float) -> float:
    """The lowest mean cost at which quality reaches `target`. NaN if it never does."""
    reached = np.flatnonzero(quality >= target - 1e-12)
    return float(cost[reached[0]]) if len(reached) else float("nan")


def gain_captured(
    score: np.ndarray,
    outcomes: Outcomes,
    cheap: tuple[float, float],
    strong: tuple[float, float],
    best: tuple[np.ndarray, np.ndarray],
) -> float:
    """How much of the possible gain over random routing a policy captures, over all budgets.

    0 means no better than sending prompts to the strong model at random. 1 means as good as
    a perfect router. `cheap` and `strong` are the (cost, quality) of always using one model,
    and `best` is the perfect router's curve.
    """
    budgets = np.linspace(cheap[0], strong[0], 201)
    line = np.interp(budgets, [cheap[0], strong[0]], [cheap[1], strong[1]])
    cost, quality = curve(score, outcomes)
    # Below its starting cost a policy cannot run, so it earns nothing there.
    reached = np.where(budgets >= cost[0], np.interp(budgets, cost, quality), line)
    perfect = np.interp(budgets, best[0], best[1])
    return float(_trapezoid(reached - line, budgets) / _trapezoid(perfect - line, budgets))


def bootstrap(statistic, n: int, samples: int, seed: int) -> tuple[float, float]:
    """95% interval of `statistic(index)` over resampled prompts."""
    rng = np.random.default_rng(seed)
    values = [statistic(rng.integers(0, n, n)) for _ in range(samples)]
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)
