"""Guesses the kind of a question from its words, so that a kind can always go to the strong model.

The router spends a fixed budget where it buys most, and programming tasks are expensive. Their
quality therefore stays below the strong model's. Who can't accept that sends them there directly.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

GROUPS = {"livecodebench": "code", "hle": "expert", "gpqa": "expert"}
_WORD = re.compile(r"\b\w\w+\b")


class Kinds:
    """TF-IDF and logistic regression, kept as plain numbers so that they fit in a JSON file."""

    def __init__(self, names: list[str], words: dict[str, int], idf, weights, bias):
        self.names, self.words = names, words
        self.idf, self.weights, self.bias = np.array(idf), np.array(weights), np.array(bias)

    @classmethod
    def fit(cls, questions: list[str], kinds: list[str], seed: int) -> Kinds:
        # The settings must match what `guess` does.
        words = TfidfVectorizer(
            max_features=5000, min_df=3, ngram_range=(1, 2), sublinear_tf=True
        ).fit(questions)
        model = LogisticRegression(
            alpha=0.1, max_iter=2000, class_weight="balanced", random_state=seed
        ).fit(words.transform(questions), kinds)
        places = {word: int(i) for word, i in words.vocabulary_.items()}
        return cls(model.classes_.tolist(), places, words.idf_, model.coef_, model.intercept_)

    def guess(self, question: str) -> str:
        found = _WORD.findall(question.lower())
        counts = Counter([*found, *map(" ".join, zip(found, found[1:], strict=False))])
        known = [(self.words[w], n) for w, n in counts.items() if w in self.words]
        score = self.bias.copy()
        if known:
            place, times = np.array(known).T
            x = (1 + np.log(times)) * self.idf[place]
            score = score + self.weights[:, place] @ (x / np.linalg.norm(x))
        return self.names[int(score.argmax())]

    def save(self, path: Path) -> None:
        numbers = {k: np.round(getattr(self, k), 4).tolist() for k in ("idf", "weights", "bias")}
        path.write_text(json.dumps({"names": self.names, "words": self.words, **numbers}))

    @classmethod
    def load(cls, path: Path) -> Kinds:
        return cls(**json.loads(path.read_text()))
