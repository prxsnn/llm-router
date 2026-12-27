"""Turn prompts and replies into numbers.

Two groups of features, used at two different moments:
  question features   known before any model is called
  answer features     known only after the cheap model has replied
"""

from __future__ import annotations

import re

import numpy as np

from .answers import agreement, final_answer, hedges, option_count

QUESTION_NAMES = [
    "chars",
    "words",
    "lines",
    "digits_share",
    "non_ascii_share",
    "question_marks",
    "options",
    "has_code",
    "mean_word_length",
    "tail_chars",
]
ANSWER_NAMES = ["reply_chars", "reply_lines", "reply_digits_share", "no_answer_found", "hedges"]
_CODE = re.compile(r"```|def |return |;\s*$|\bfunction\b", re.MULTILINE)


def visible_text(prompt: str, keep: str, max_chars: int) -> str:
    """The part of a prompt that the embedding model will see."""
    return prompt[-max_chars:] if keep == "tail" else prompt[:max_chars]


def question_features(prompt: str) -> list[float]:
    """Simple properties of the prompt."""
    words = prompt.split()
    size = max(len(prompt), 1)
    return [
        len(prompt),
        len(words),
        prompt.count("\n") + 1,
        sum(c.isdigit() for c in prompt) / size,
        sum(ord(c) > 127 for c in prompt) / size,
        prompt.count("?"),
        option_count(prompt),
        float(bool(_CODE.search(prompt))),
        sum(map(len, words)) / max(len(words), 1),
        len(prompt.strip().split("\n\n")[-1]),
    ]


def answer_features(prompt: str, reply: str) -> list[float]:
    """Simple properties of the cheap model's reply."""
    size = max(len(reply), 1)
    return [
        len(reply),
        reply.count("\n") + 1,
        sum(c.isdigit() for c in reply) / size,
        float(not final_answer(prompt, reply)),
        float(hedges(reply)),
    ]


def question_matrix(prompts: list[str]) -> np.ndarray:
    return np.array([question_features(p) for p in prompts], dtype=np.float32)


def answer_matrix(prompts: list[str], replies: list[str]) -> np.ndarray:
    pairs = zip(prompts, replies, strict=True)
    return np.array([answer_features(p, r) for p, r in pairs], dtype=np.float32)


def agreement_column(prompts: list[str], first: list[str], second: list[str]) -> np.ndarray:
    triples = zip(prompts, first, second, strict=True)
    return np.array([[agreement(p, a, b)] for p, a, b in triples], dtype=np.float32)


class Embedder:
    """A sentence-transformers model that sees the configured part of each prompt."""

    def __init__(self, config: dict, keep: str | None = None):
        from sentence_transformers import SentenceTransformer

        settings = config["embedding"]
        self.keep = keep or settings["keep"]
        self.max_chars = settings["max_chars"]
        self.batch_size = settings["batch_size"]
        self.model = SentenceTransformer(settings["name"], device="cpu")

    def encode(self, prompts: list[str], progress: bool = False) -> np.ndarray:
        texts = [visible_text(p, self.keep, self.max_chars) for p in prompts]
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=progress,
            convert_to_numpy=True,
        ).astype(np.float32)
