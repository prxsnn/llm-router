"""The demo page's recorded questions.

They run through the same gateway code as live requests. Only the calls to the models are replaced,
by answers that real models gave in a public benchmark, with the benchmark's grades and prices.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..bundle import Router
from .providers import Reply
from .service import Cache, Gateway, Models
from .store import Store

FILE = Path(__file__).with_name("examples.json")


class RecordedProvider:
    """Gives back the saved answer of a model to a saved prompt."""

    def __init__(self, examples: list[dict]):
        self.saved = {
            (e["prompt"], a["model"]): Reply(a["text"], *a["tokens"])
            for e in examples
            for a in e["answers"].values()
        }

    async def chat(self, model: str, messages: list[dict], on_text=None, **options) -> Reply:
        return self.saved[messages[-1]["content"], model]


class Recorded:
    """Replays a saved question with any spending plan."""

    def __init__(self, router: Router):
        saved = json.loads(FILE.read_text(encoding="utf-8"))
        self.test, self.examples = saved["test"], {e["id"]: e for e in saved["examples"]}
        models = self.test["models"]
        self.gateway = Gateway(
            router,
            RecordedProvider(saved["examples"]),
            Store(":memory:"),
            Models(models["cheap"], models["second_opinion"], models["strong"]),
            self.test["prices"],
            Cache(0, 0),
        )

    def overview(self) -> dict:
        keys = ("id", "kind", "source", "question")
        return {
            "test": self.test,
            "examples": [{k: e[k] for k in keys} for e in self.examples.values()],
        }

    async def replay(self, name: str, plan: str) -> dict:
        example = self.examples[name]
        answer = await self.gateway.answer([{"role": "user", "content": example["prompt"]}], plan)
        answers = {
            role: {k: a[k] for k in ("model", "text", "right")}
            | {"cost_usd": self.gateway.price(a["model"], Reply("", *a["tokens"]))}
            for role, a in example["answers"].items()
        }
        returned = next(a for a in answers.values() if a["model"] == answer.model)
        return {
            "question": example["question"],
            "source": example["source"],
            "answers": answers,
            "router": {
                "plan": plan,
                "action": answer.action,
                "asked_second": self.gateway.router.asks_second(example["prompt"]),
                "reason": answer.reason,
                "model": answer.model,
                "right": returned["right"],
                "cost_usd": answer.cost,
                "strong_only_cost_usd": answers["strong"]["cost_usd"],
            },
        }
