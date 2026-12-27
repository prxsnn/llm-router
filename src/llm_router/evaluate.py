"""Shared pieces of the experiments: loading, outcomes, and one summary row per policy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import load_config
from .features import question_matrix
from .policy import Outcomes, bootstrap, cost_to_reach, curve, gain_captured, quality_at_cost


@dataclass
class Bench:
    """The prepared table plus the outcome columns for the configured model pair."""

    table: pd.DataFrame
    config: dict
    questions: np.ndarray
    embeddings: np.ndarray

    @classmethod
    def load(cls, keep: str | None = None) -> Bench:
        config = load_config()
        folder = config["data"]["dir"]
        table = pd.read_parquet(f"{folder}/table.parquet")
        keep = keep or config["embedding"]["keep"]
        return cls(
            table,
            config,
            question_matrix(table["prompt"].tolist()),
            np.load(f"{folder}/embeddings_{keep}.npy"),
        )

    def index(self, split: str) -> np.ndarray:
        return np.flatnonzero((self.table["split"] == split).to_numpy())

    def quality(self, role: str) -> np.ndarray:
        return self.table[f"quality:{self.config['models'].get(role, role)}"].to_numpy()

    def cost(self, role: str) -> np.ndarray:
        return self.table[f"cost:{self.config['models'].get(role, role)}"].to_numpy()

    def reply(self, role: str) -> list[str]:
        return self.table[f"reply:{self.config['models'].get(role, role)}"].tolist()

    @property
    def gain(self) -> np.ndarray:
        return self.quality("strong") - self.quality("cheap")

    def route_outcomes(self) -> Outcomes:
        """Decide before calling anything: pay for exactly one model."""
        return Outcomes(
            self.quality("cheap"), self.cost("cheap"), self.quality("strong"), self.cost("strong")
        )

    def cascade_outcomes(self, second: str | None = None) -> Outcomes:
        """Call the cheap model first, then decide. An escalation pays for every call made."""
        checked = self.cost("cheap") + (self.cost(second) if second else 0.0)
        return Outcomes(
            self.quality("cheap"), checked, self.quality("strong"), checked + self.cost("strong")
        )


def perfect_curve(route: Outcomes) -> tuple[np.ndarray, np.ndarray]:
    """The best any router could do: spend first where quality gained per dollar is highest."""
    gain = route.escalate_quality - route.keep_quality
    extra = np.maximum(route.escalate_cost - route.keep_cost, 1e-9)
    # Prompts with no gain are never escalated, so quality stays flat once the gains run out.
    cost, quality = curve(np.where(gain > 0, gain / extra, -1e9 + gain), route)
    return cost, np.maximum.accumulate(quality)


def summarise(
    score: np.ndarray, outcomes: Outcomes, route: Outcomes, samples: int = 0, seed: int = 0
) -> dict:
    """The numbers reported for one policy. `route` supplies the fixed reference points."""
    cheap = (route.keep_cost.mean(), route.keep_quality.mean())
    strong = (route.escalate_cost.mean(), route.escalate_quality.mean())
    cost, quality = curve(score, outcomes)
    row = {"gain_captured": gain_captured(score, outcomes, cheap, strong, perfect_curve(route))}
    for share in (0.25, 0.5, 0.75):
        row[f"quality_at_{int(share * 100)}pct_cost"] = quality_at_cost(
            cost, quality, share * strong[0]
        )
    for level in (0.95, 0.98, 1.0):
        reached = cost_to_reach(cost, quality, level * strong[1])
        row[f"cost_share_for_{int(level * 100)}pct_quality"] = reached / strong[0]
    if samples:

        def resampled(index: np.ndarray) -> float:
            r = route.take(index)
            return gain_captured(
                score[index],
                outcomes.take(index),
                (r.keep_cost.mean(), r.keep_quality.mean()),
                (r.escalate_cost.mean(), r.escalate_quality.mean()),
                perfect_curve(r),
            )

        row["gain_low"], row["gain_high"] = bootstrap(resampled, len(score), samples, seed)
    return row


def against_random(
    quality: np.ndarray, cost: np.ndarray, cheap: tuple, strong: tuple, samples: int = 2000
) -> dict:
    """The share of the strong model's quality that a policy keeps, next to a router that sends
    questions at random until it has spent the same. 95% intervals over questions.

    `cheap` and `strong` are (quality, cost) per question of always using that model."""

    def measure(rows: np.ndarray) -> tuple:
        (weak, low), (best, full) = ([v[rows].mean(-1) for v in pair] for pair in (cheap, strong))
        sent = np.clip((cost[rows].mean(-1) - low) / (full - low), 0, 1)
        share = cost[rows].mean(-1) / full
        return quality[rows].mean(-1) / best, (weak + sent * (best - weak)) / best, share

    count = len(cost)
    kept, at_random, share = measure(np.arange(count))
    rng = np.random.default_rng(42)
    parts = [measure(rng.integers(0, count, (100, count))) for _ in range(samples // 100)]
    again = [np.concatenate(values) for values in zip(*parts, strict=True)]
    return {
        "cost share": share,
        "cost share, interval": np.percentile(again[2], [2.5, 97.5]).tolist(),
        "quality": quality.mean(),
        "kept": kept,
        "kept, interval": np.percentile(again[0], [2.5, 97.5]).tolist(),
        "random mix keeps": at_random,
        "better than random by": kept - at_random,
        "better, interval": np.percentile(again[0] - again[1], [2.5, 97.5]).tolist(),
    }
