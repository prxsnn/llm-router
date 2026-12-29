"""Read the final answer out of a model's reply, and compare two replies.

Nothing here looks at the correct answer. That matters: the service has to run the
same code on live traffic, where the correct answer is unknown.
"""

from __future__ import annotations

import ast
import re

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_LETTER = re.compile(r"\b([A-J])\b")
_OPTION_LINE = re.compile(r"^\s*([A-J])\)", re.MULTILINE)
_ANY_OPTION = re.compile(r"^\s*([A-Z])[).]\s", re.MULTILINE)
_BOXED = re.compile(r"\\boxed\s*\{")
_ANSWER = re.compile(r"^\W*(?:final\s+)?answer\W*?[:=]\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_LAYOUT = re.compile(r"\s|\\left|\\right|\\,|\$")
_HEDGES = ("i'm sorry", "i am sorry", "cannot", "can't", "not sure", "unable to", "as an ai")


def unwrap(text: object) -> str:
    """RouterBench stores text as the string form of a Python list. Undo that."""
    raw = str(text)
    if raw.startswith("["):
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return raw
        if isinstance(value, list):
            return "\n".join(str(item) for item in value)
    return raw


def numbers(text: str) -> list[float]:
    """Every number in the text, in order, ignoring thousands separators."""
    return [float(match.replace(",", "")) for match in _NUMBER.findall(text)]


def last_line(text: str) -> str:
    """The last line that has any content."""
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else ""


def option_count(prompt: str) -> int:
    """How many lettered options a multiple-choice prompt offers (0 if it is not one)."""
    return len(set(_OPTION_LINE.findall(prompt)))


def has_options(prompt: str) -> bool:
    """Whether the prompt is multiple choice, with options marked "A)" or "A.".

    Only then can the letters of two replies be compared. `option_count` knows only "A)", the form
    of RouterBench, and stays as it is because the trained models use it.
    """
    return len(set(_ANY_OPTION.findall(prompt))) >= 2


def final_answer(prompt: str, reply: str) -> str:
    """Reduce a reply to a short comparable answer: a letter, a number, or its words."""
    if option_count(prompt) >= 2:
        match = _LETTER.search(reply)
        return match.group(1) if match else ""
    found = numbers(last_line(reply))
    if found:
        return f"{found[-1]:g}"
    return " ".join(re.findall(r"\w+", reply.lower()))[:400]


def asked_answer(reply: str) -> str:
    r"""Only the final answer, if the reply marks it: a last line "Answer: C", or \boxed{...}.

    Models of 2025 explain first and answer at the end, so without this step two long replies with
    the same answer look different. A reply without such a mark comes back unchanged.
    """
    boxes = list(_BOXED.finditer(reply))
    if boxes:
        start = end = boxes[-1].end()
        depth = 1
        while end < len(reply) and depth:
            depth += {"{": 1, "}": -1}.get(reply[end], 0)
            end += 1
        return _LAYOUT.sub("", reply[start : end - 1]).replace("dfrac", "frac")
    marked = _ANSWER.findall(reply)
    return marked[-1].strip(" $*`.") if marked else reply


def agreement(prompt: str, reply_a: str, reply_b: str) -> float:
    """1.0 when two replies give the same final answer, otherwise their word overlap.

    Letters and numbers either match or do not. Free text gets partial credit through
    the Jaccard overlap of its words.
    """
    a, b = final_answer(prompt, reply_a), final_answer(prompt, reply_b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a.split()) > 1 or len(b.split()) > 1:
        words_a, words_b = set(a.split()), set(b.split())
        return len(words_a & words_b) / len(words_a | words_b)
    return 0.0


def hedges(reply: str) -> bool:
    """True when the reply apologises, refuses, or says it is unsure."""
    lowered = reply.lower()
    return any(phrase in lowered for phrase in _HEDGES)
