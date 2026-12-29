"""The full policy: decide on the question, and pay for the answer check only when it is worth it.

risk from the question alone is very high  ->  go straight to the strong model
risk from the question alone is very low   ->  return the cheap answer unchecked
otherwise                                  ->  check the cheap answer, then keep or escalate
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Thresholds:
    direct: float  # question score at or above this skips the cheap model
    skip: float  # question score at or below this skips the check
    escalate: float  # checked score at or above this calls the strong model

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Costs:
    cheap: np.ndarray
    second: np.ndarray
    strong: np.ndarray


def apply(
    limits: Thresholds,
    question: np.ndarray,
    checked: np.ndarray,
    cheap_quality: np.ndarray,
    strong_quality: np.ndarray,
    costs: Costs,
) -> dict:
    """What fixed thresholds cost and achieve on a set of prompts."""
    direct = question >= limits.direct
    skip = ~direct & (question <= limits.skip)
    check = ~direct & ~skip
    escalate = check & (checked >= limits.escalate)
    use_strong = direct | escalate
    cost = (
        np.where(direct, costs.strong, costs.cheap) + check * costs.second + escalate * costs.strong
    )
    quality = np.where(use_strong, strong_quality, cheap_quality)
    return {
        "cost": float(cost.mean()),
        "quality": float(quality.mean()),
        "share_direct": float(direct.mean()),
        "share_unchecked": float(skip.mean()),
        "share_escalated": float(escalate.mean()),
        "share_strong": float(use_strong.mean()),
        "per_prompt_cost": cost,
        "per_prompt_quality": quality,
    }


def fit(
    budget: float,
    question: np.ndarray,
    checked: np.ndarray,
    cheap_quality: np.ndarray,
    strong_quality: np.ndarray,
    costs: Costs,
    direct_shares: tuple[float, ...] = (0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5),
    skip_shares: tuple[float, ...] = (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
) -> Thresholds:
    """Thresholds with the best quality whose mean cost stays within `budget`."""
    best, best_quality = None, -np.inf
    for d in direct_shares:
        high = np.quantile(question, 1 - d) if d else np.inf
        direct = question >= high
        for s in skip_shares:
            low = np.quantile(question, s) if s else -np.inf
            skip = ~direct & (question <= low)
            check = ~direct & ~skip
            base_cost = (np.where(direct, costs.strong, costs.cheap) + check * costs.second).mean()
            base_quality = np.where(direct, strong_quality, cheap_quality).mean()
            rows = np.flatnonzero(check)
            order = rows[np.argsort(-checked[rows], kind="stable")]
            cost = base_cost + np.concatenate([[0], np.cumsum(costs.strong[order])]) / len(question)
            quality = base_quality + np.concatenate(
                [[0], np.cumsum((strong_quality - cheap_quality)[order])]
            ) / len(question)
            allowed = np.flatnonzero(cost <= budget)
            if len(allowed) == 0:
                continue
            pick = allowed[np.argmax(quality[allowed])]
            if quality[pick] > best_quality:
                limit = np.inf if pick == 0 else float(checked[order[pick - 1]])
                best, best_quality = Thresholds(float(high), float(low), limit), quality[pick]
    if best is None:
        raise ValueError("No setting fits this budget")
    return best


def fit_plans(
    shares: list[float], gaps: list[float], valid: tuple, test: tuple
) -> tuple[dict, dict, dict, dict]:
    """Thresholds for every spending plan, and again for other ratios of the two prices.

    `valid` and `test` hold the arguments that `fit` takes after the budget. Returns the plans and
    their test results, then the same two by price gap. For the gaps the second opinion, where it is
    asked, costs as much as the cheap answer: often it is the cheap model again, or one like it.
    """
    plans, results, by_gap, gap_results = {}, {}, {}, {}

    def report(limits: Thresholds, test: tuple) -> dict:
        got = apply(limits, *test)
        return {
            "test_cost_share": got["cost"] / test[-1].strong.mean(),
            "test_share_of_strong_quality": got["quality"] / test[3].mean(),
            "share_checked": 1 - got["share_direct"] - got["share_unchecked"],
        }

    for share in shares:
        plans[str(share)] = limits = fit(share * valid[-1].strong.mean(), *valid)
        results[str(share)] = report(limits, test)

    now = valid[-1].strong.mean() / valid[-1].cheap.mean()
    wide = tuple(np.round(np.arange(0, 1.01, 0.05), 2))
    for gap in gaps:

        def priced(part: tuple, scale: float = gap / now) -> tuple:
            *known, costs = part
            second = np.where(costs.second > 0, costs.cheap, 0)
            return *known, Costs(costs.cheap, second, costs.strong * scale)

        by_gap[str(gap)], gap_results[str(gap)] = {}, {}
        for share in (*shares, 0.8, 0.9):
            try:
                limits = fit(share * priced(valid)[-1].strong.mean(), *priced(valid), wide, wide)
            except ValueError:  # the cheap model alone already costs more than this share
                continue
            by_gap[str(gap)][str(share)] = limits
            gap_results[str(gap)][str(share)] = report(limits, priced(test))
    return plans, results, by_gap, gap_results
