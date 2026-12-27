"""The request path: cache, budget, route, call, check, escalate, record."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass

from ..bundle import Decision, Router
from .providers import ChatProvider, ProviderError, Reply
from .store import Store

log = logging.getLogger("gateway")


@dataclass(frozen=True)
class Models:
    cheap: str
    second: str
    strong: str


@dataclass
class Answer:
    id: str
    text: str
    model: str
    action: str
    reason: str
    cost: float
    strong_only_cost: float
    latency_ms: float
    input_tokens: int
    output_tokens: int
    score: float | None = None


class Cache:
    """Keeps recent answers to exactly the same request. Oldest entries leave first."""

    def __init__(self, entries: int, seconds: float):
        self.entries, self.seconds = entries, seconds
        self.items: OrderedDict[str, tuple[float, Answer]] = OrderedDict()

    def get(self, key: str) -> Answer | None:
        found = self.items.get(key)
        if found is None:
            return None
        if time.monotonic() - found[0] > self.seconds:
            del self.items[key]
            return None
        self.items.move_to_end(key)
        return found[1]

    def put(self, key: str, answer: Answer) -> None:
        self.items[key] = (time.monotonic(), answer)
        self.items.move_to_end(key)
        while len(self.items) > self.entries:
            self.items.popitem(last=False)


def as_prompt(messages: list[dict]) -> str:
    """The text the router reads: instructions first, then the latest user message."""
    system = [m["content"] for m in messages if m["role"] == "system"]
    user = [m["content"] for m in messages if m["role"] == "user"]
    return "\n\n".join([*system, *user[-1:]])


class Gateway:
    def __init__(
        self,
        router: Router,
        provider: ChatProvider,
        store: Store,
        models: Models,
        prices: dict[str, list[float]],
        cache: Cache,
        monthly_budget: float | None = None,
    ):
        self.router, self.provider, self.store = router, provider, store
        self.models, self.prices, self.cache = models, prices, cache
        self.monthly_budget = monthly_budget

    def price(self, model: str, reply: Reply) -> float:
        per_input, per_output = self.prices.get(model, (0.0, 0.0))
        return (reply.input_tokens * per_input + reply.output_tokens * per_output) / 1e6

    def price_gap(self) -> float | None:
        """How many times the strong model costs as much as the cheap one, for a request with three
        times as many tokens read as written."""
        cheap, strong = (
            3 * read + written
            for read, written in (
                self.prices.get(m, (0.0, 0.0)) for m in (self.models.cheap, self.models.strong)
            )
        )
        return strong / cheap if cheap and strong else None

    async def answer(self, messages: list[dict], plan: str, **options) -> Answer:
        started = time.perf_counter()
        key = hashlib.sha256(
            json.dumps([messages, plan, options], sort_keys=True).encode()
        ).hexdigest()
        # Only repeatable requests are cached: at a higher temperature people expect variety.
        can_cache = options.get("temperature", 0) == 0
        found = self.cache.get(key) if can_cache else None
        if found is not None:
            result = Answer(
                **{
                    **found.__dict__,
                    "id": self._new_id(),
                    "action": "cached",
                    "cost": 0.0,
                    "reason": "the same request was answered recently",
                }
            )
        else:
            result = await self._decide(messages, plan, options)
            # An answer given only because a model was down should not be repeated for an hour.
            if can_cache and result.action not in ("fallback", "budget"):
                self.cache.put(key, result)
        result.latency_ms = 1000 * (time.perf_counter() - started)
        self._record(result, plan, len(as_prompt(messages)))
        return result

    async def _decide(self, messages: list[dict], plan: str, options: dict) -> Answer:
        prompt = as_prompt(messages)
        if self.monthly_budget is not None and self.store.spent_this_month() >= self.monthly_budget:
            reply = await self.provider.chat(self.models.cheap, messages, **options)
            return self._build(
                reply,
                self.models.cheap,
                "budget",
                "the monthly budget is used up",
                {self.models.cheap: reply},
            )

        first = self.router.before(prompt, plan)
        return await self._route(messages, prompt, plan, first, options)

    async def _route(
        self, messages: list[dict], prompt: str, plan: str, first: Decision, options: dict
    ) -> Answer:
        if first.action == "strong":
            try:
                reply = await self.provider.chat(self.models.strong, messages, **options)
                return self._build(
                    reply, self.models.strong, "direct", first.reason, {self.models.strong: reply}
                )
            except ProviderError as error:
                reply = await self.provider.chat(self.models.cheap, messages, **options)
                return self._build(
                    reply, self.models.cheap, "fallback", str(error), {self.models.cheap: reply}
                )

        wanted = [self.models.cheap] + ([self.models.second] if first.action == "check" else [])
        got = await asyncio.gather(
            *(self.provider.chat(m, messages, **options) for m in wanted), return_exceptions=True
        )
        for item in got:
            if isinstance(item, BaseException) and not isinstance(item, ProviderError):
                raise item
        calls = {m: r for m, r in zip(wanted, got, strict=True) if isinstance(r, Reply)}
        cheap, second = calls.get(self.models.cheap), calls.get(self.models.second)
        if cheap is None:
            decision = Decision("strong", first.score, "the cheap model was unavailable")
        elif first.action == "cheap":
            decision = first
        else:
            decision = self.router.after(prompt, cheap.text, second.text if second else None, plan)
        if decision.action == "cheap":
            return self._build(
                cheap, self.models.cheap, "kept", decision.reason, calls, decision.score
            )
        try:
            strong = await self.provider.chat(self.models.strong, messages, **options)
        except ProviderError as error:
            if cheap is None:
                raise
            return self._build(
                cheap, self.models.cheap, "fallback", str(error), calls, decision.score
            )
        calls[self.models.strong] = strong
        return self._build(
            strong, self.models.strong, "escalated", decision.reason, calls, decision.score
        )

    @staticmethod
    def _new_id() -> str:
        return f"req-{uuid.uuid4().hex[:16]}"

    def _build(
        self,
        reply: Reply,
        model: str,
        action: str,
        reason: str,
        calls: dict[str, Reply],
        score: float | None = None,
    ) -> Answer:
        cost = sum(self.price(name, call) for name, call in calls.items())
        # When the strong model was not called, its bill is estimated from the same token counts.
        strong_only = self.price(self.models.strong, calls.get(self.models.strong, reply))
        return Answer(
            self._new_id(),
            reply.text,
            model,
            action,
            reason,
            cost,
            strong_only,
            0.0,
            reply.input_tokens,
            reply.output_tokens,
            score,
        )

    def _record(self, answer: Answer, plan: str, prompt_chars: int) -> None:
        row = {
            "id": answer.id,
            "created": time.time(),
            "plan": plan,
            "action": answer.action,
            "model": answer.model,
            "score": answer.score,
            "reason": answer.reason,
            "cost": answer.cost,
            "strong_only_cost": answer.strong_only_cost,
            "latency_ms": answer.latency_ms,
            "prompt_chars": prompt_chars,
        }
        self.store.add(row)
        log.info(json.dumps({k: v for k, v in row.items() if v is not None}))
