"""The scorers that are compared. Each one learns how much a prompt gains from the strong model."""

from __future__ import annotations

import os

import lightgbm as lgb
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Two training scripts that both use every core slow each other down badly, so it can be capped.
THREADS = int(os.environ.get("ROUTER_THREADS", "-1"))


def lightgbm_model(
    x: np.ndarray,
    y: np.ndarray,
    config: dict,
    objective: str = "regression",
    seed: int | None = None,
    weight: np.ndarray | None = None,
) -> lgb.LGBMRegressor:
    """Gradient-boosted trees. `cross_entropy` accepts any target between 0 and 1."""
    model = lgb.LGBMRegressor(
        objective=objective,
        random_state=config["seed"] if seed is None else seed,
        n_jobs=THREADS,
        verbosity=-1,
        **config["lightgbm"],
    )
    return model.fit(x, y, sample_weight=weight)


def tfidf_scores(
    train_text: list[str], y: np.ndarray, *others: list[str], seed: int
) -> list[np.ndarray]:
    """TF-IDF words into logistic regression on "is the strong model better here?"."""
    words = TfidfVectorizer(max_features=50_000, min_df=3, ngram_range=(1, 2), sublinear_tf=True)
    matrix = words.fit_transform(train_text)
    model = LogisticRegression(max_iter=1000, random_state=seed).fit(matrix, y)
    return [model.predict_proba(words.transform(text))[:, 1] for text in others]


def logistic_scores(
    x: np.ndarray, y: np.ndarray, *others: np.ndarray, seed: int
) -> list[np.ndarray]:
    """Logistic regression on the embedding."""
    model = make_pipeline(
        StandardScaler(), LogisticRegression(alpha=100, max_iter=1000, random_state=seed)
    )
    model.fit(x, y)
    return [model.predict_proba(other)[:, 1] for other in others]


def neighbour_scores(
    x: np.ndarray, gain: np.ndarray, *others: np.ndarray, k: int
) -> list[np.ndarray]:
    """Average gain among the k most similar training prompts."""
    index = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute").fit(x)
    return [gain[index.kneighbors(other, return_distance=False)].mean(axis=1) for other in others]


def task_average_scores(
    train_task: np.ndarray, gain: np.ndarray, *others: np.ndarray
) -> list[np.ndarray]:
    """Average gain of the prompt's benchmark task. Needs a task name real traffic does not have."""
    means = {task: gain[train_task == task].mean() for task in np.unique(train_task)}
    return [np.array([means.get(t, gain.mean()) for t in other]) for other in others]


class CostModel:
    """Predicts what the strong model will charge, from prompt length and shape.

    The input price is known in advance but the reply length is not, so cost is estimated
    from training prompts with a log-linear regression on the question features.
    """

    def __init__(self, questions: np.ndarray, cost: np.ndarray):
        self.model = make_pipeline(StandardScaler(), Ridge(1.0))
        self.model.fit(self._inputs(questions), np.log(np.maximum(cost, 1e-7)))
        self.low, self.high = np.quantile(cost, [0.001, 0.999])

    @staticmethod
    def _inputs(questions: np.ndarray) -> np.ndarray:
        return np.hstack([np.log1p(np.abs(questions)), questions[:, 3:8]])

    def predict(self, questions: np.ndarray) -> np.ndarray:
        return np.clip(np.exp(self.model.predict(self._inputs(questions))), self.low, self.high)


class TreeCostModel:
    """The same prediction with boosted trees, for strong models that think before they answer.

    Their bill depends on how long they think, which the shape of the question hardly shows. The
    length of the cheap answer shows it better, so this model can read the cheap answer as well.
    """

    def __init__(self, x: np.ndarray, cost: np.ndarray, config: dict):
        self.model = lightgbm_model(x, np.log(np.maximum(cost, 1e-7)), config)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.exp(self.model.predict(x))
