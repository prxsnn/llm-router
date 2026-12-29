"""The trained router as one folder of plain files: LightGBM text models and a JSON file.

Plain files are used instead of pickles because loading a pickle can run code, and because
they can be read and compared in a pull request.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .answers import agreement, asked_answer, has_options
from .features import QUESTION_NAMES, answer_features, question_features
from .kinds import Kinds
from .models import CostModel
from .two_stage import Thresholds

PRICE_FILES = ("price_question.txt", "price_check.txt")


@dataclass(frozen=True)
class Decision:
    action: str  # "strong", "cheap" or "check"
    score: float  # expected quality gained per dollar spent on the strong model
    reason: str


class Router:
    """Makes the two decisions: before any call, and after the cheap answer arrives.

    There are two kinds. The router for models of 2023 predicts the strong model's bill with a
    formula (`price`). The one for models of 2025 uses two more tree models (`price_models`), and
    compares only the marked final answers of long replies.
    """

    def __init__(
        self,
        question_model: lgb.Booster,
        check_model: lgb.Booster,
        price: dict | None,
        plans: dict[str, Thresholds],
        info: dict,
        by_gap: dict[str, dict[str, Thresholds]] | None = None,
        price_models: tuple[lgb.Booster, lgb.Booster] | None = None,
        kinds: Kinds | None = None,
    ):
        self.question_model, self.check_model = question_model, check_model
        self.price, self.plans, self.info = price, plans, info
        self.by_gap, self.price_models = by_gap or {}, price_models
        self.kinds, self.always_strong = kinds, frozenset()

    def send_always(self, names: set[str]) -> None:
        """Kinds of question that go to the strong model whatever the plan says."""
        known = set(self.kinds.names) - {"other"} if self.kinds else set()
        if not names <= known:
            raise ValueError(f"Unknown kinds {sorted(names - known)}. Choose from {sorted(known)}")
        self.always_strong = frozenset(names)

    def use_price_gap(self, gap: float) -> str | None:
        """Take the plans that were fitted for this ratio of the strong price to the cheap one.

        The check asks two cheap models. With a small gap it costs more than it saves, so those
        plans decide from the question alone. Returns the gap, or None if the main plans stay."""
        fitted = sorted(self.by_gap, key=float)
        if not fitted or gap > float(fitted[-1]):
            return None
        chosen = max((g for g in fitted if float(g) <= gap), key=float, default=fitted[0])
        self.plans = self.by_gap[chosen]
        self.info = {**self.info, "test_results": self.info["test_results_by_gap"][chosen]}
        return chosen

    @staticmethod
    def export_cost_model(model: CostModel) -> dict:
        scaler, ridge = model.model[0], model.model[-1]
        return {
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "weights": ridge.coef_.tolist(),
            "bias": float(ridge.intercept_),
            "low": float(model.low),
            "high": float(model.high),
        }

    def expected_cost(self, features: np.ndarray, answered: bool) -> float:
        """What the strong model is likely to charge, relative to the prices it was trained on."""
        if self.price_models:
            return math.exp(float(self.price_models[answered].predict(features)[0]))
        question = features[:, : len(QUESTION_NAMES)]
        x = (CostModel._inputs(question)[0] - self.price["mean"]) / np.array(self.price["scale"])
        value = math.exp(float(x @ np.array(self.price["weights"])) + self.price["bias"])
        return min(max(value, self.price["low"]), self.price["high"])

    def before(self, prompt: str, plan: str) -> Decision:
        """Decide from the prompt alone."""
        limits = self.plans[plan]
        x = np.array([question_features(prompt)], dtype=np.float32)
        score = float(self.question_model.predict(x)[0]) / self.expected_cost(x, answered=False)
        if self.always_strong and (kind := self.kinds.guess(prompt)) in self.always_strong:
            return Decision("strong", score, f"{kind} questions always go to the strong model")
        if score >= limits.direct:
            return Decision(
                "strong", score, "the strong model is likely to be worth its price for this prompt"
            )
        if score <= limits.skip:
            return Decision("cheap", score, "the strong model is unlikely to be worth its price")
        return Decision("check", score, "worth checking the cheap answer first")

    def asks_second(self, prompt: str) -> bool:
        """Whether a second cheap model is worth asking. For models of 2025 only on multiple choice:
        two free texts can't be compared well enough to pay for the second one."""
        return self.info.get("second_opinion") != "multiple choice" or has_options(prompt)

    def after(self, prompt: str, cheap_reply: str, second_reply: str | None, plan: str) -> Decision:
        """Decide again once the cheap answer, and a second opinion if one was asked, are there."""
        replies = [cheap_reply, second_reply or ""]
        if self.price_models:
            replies = [asked_answer(reply) for reply in replies]
        # An opinion that was asked for and is missing counts as disagreement, so a failure leans
        # towards quality. One that is never asked for is an empty value for the trees.
        asked = self.asks_second(prompt)
        agree = math.nan if not asked else agreement(prompt, *replies) if second_reply else 0.0
        known = question_features(prompt) + answer_features(prompt, cheap_reply)
        x = np.array([[*known, agree]], dtype=np.float32)
        score = float(self.check_model.predict(x)[0])
        score /= self.expected_cost(x[:, :-1], answered=True)
        strong = score >= self.plans[plan].escalate
        if not asked:
            seen = " (judged by the cheap answer)"
        elif not second_reply:
            seen = " (the second opinion is missing)"
        elif agree in (0, 1):
            against = strong == (agree == 1)  # the other signs outweighed the second opinion
            words = "both cheap answers agree" if agree else "the two cheap answers differ"
            seen = f", {'although' if against else 'and'} {words}"
        else:
            seen = f" (the two cheap answers agree {agree:.0%})"
        if strong:
            return Decision("strong", score, f"the strong model is worth its price here{seen}")
        return Decision("cheap", score, f"the cheap answer is good enough{seen}")

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.question_model.save_model(folder / "question.txt")
        self.check_model.save_model(folder / "check.txt")
        for name, model in zip(PRICE_FILES, self.price_models or (), strict=False):
            model.save_model(folder / name)
        if self.kinds:
            self.kinds.save(folder / "kinds.json")
        limits = {name: plan.as_dict() for name, plan in self.plans.items()}
        by_gap = {
            gap: {name: plan.as_dict() for name, plan in plans.items()}
            for gap, plans in self.by_gap.items()
        }
        saved = {"price": self.price, "plans": limits, "plans_by_gap": by_gap, "info": self.info}
        (folder / "router.json").write_text(json.dumps(saved, indent=2))

    @classmethod
    def load(cls, folder: Path) -> Router:
        saved = json.loads((folder / "router.json").read_text())
        files = [folder / name for name in PRICE_FILES]
        return cls(
            lgb.Booster(model_file=folder / "question.txt"),
            lgb.Booster(model_file=folder / "check.txt"),
            saved["price"],
            {name: Thresholds(**limits) for name, limits in saved["plans"].items()},
            saved["info"],
            {
                gap: {name: Thresholds(**limits) for name, limits in plans.items()}
                for gap, plans in saved.get("plans_by_gap", {}).items()
            },
            tuple(lgb.Booster(model_file=f) for f in files) if files[0].exists() else None,
            Kinds.load(folder / "kinds.json") if (folder / "kinds.json").exists() else None,
        )
