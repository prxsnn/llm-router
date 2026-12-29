"""The web layer: request checking, access key, rate limit, metrics and the dashboard."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field

from ..bundle import Router
from ..config import ROOT, load_config
from .providers import ChatProvider, Interrupted, ProviderError
from .recorded import Recorded
from .service import ANYONE, STRONG_PLAN, Answer, BudgetUsedUp, Cache, Gateway, Models, User
from .store import Store

MAX_CHARS = 60_000
log = logging.getLogger("gateway")


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=MAX_CHARS)


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatRequest(BaseModel):
    """The part of the chat-completions format that the gateway supports."""

    model_config = ConfigDict(extra="forbid")
    model: str = Field(
        "auto",
        description='"auto", a plan such as "auto-0.3" for 30% of the cost, or "strong" for '
        "requests where a cheap answer would be a risk",
    )
    messages: list[Message] = Field(min_length=1, max_length=100)
    temperature: float = Field(0, ge=0, le=2)
    max_tokens: int = Field(1024, ge=1, le=8192)
    stream: bool = False
    stream_options: StreamOptions | None = None


class RouteRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=MAX_CHARS)
    plan: str | None = None


class CheckRequest(RouteRequest):
    cheap_reply: str = Field(max_length=MAX_CHARS)
    second_reply: str | None = Field(None, max_length=MAX_CHARS)


class Feedback(BaseModel):
    id: str
    correct: bool


class RateLimit:
    """At most `limit` requests per caller in any `seconds` seconds."""

    def __init__(self, limit: int, seconds: float = 60):
        self.limit, self.seconds, self.seen = limit, seconds, defaultdict(deque)

    def allow(self, caller: str) -> bool:
        now, times = time.monotonic(), self.seen[caller]
        while times and now - times[0] > self.seconds:
            times.popleft()
        if len(times) >= self.limit:
            return False
        times.append(now)
        if len(self.seen) > 10_000:
            self.seen = defaultdict(deque, {k: v for k, v in self.seen.items() if v})
        return True


def read_users(text: str) -> dict[str, User]:
    """`asha:key1:5, ravi:key2` gives Asha 5 dollars a month, and Ravi no limit of their own."""
    users = {}
    for entry in filter(None, (part.strip() for part in text.split(","))):
        name, key, budget = [*entry.split(":"), ""][:3]
        if not name or not key or key in users:
            raise ValueError("USER_KEYS needs a name and a different key for every user")
        users[key] = User(name, float(budget) if budget else None)
    return users


def create_app(gateway: Gateway | None = None, access_key: str | None = None) -> FastAPI:
    config = load_config()
    settings = config["gateway"]
    access_key = access_key if access_key is not None else os.environ.get("GATEWAY_KEY", "")
    users = read_users(os.environ.get("USER_KEYS", "")) | (
        {access_key: ANYONE} if access_key else {}
    )
    limiter = RateLimit(int(os.environ.get("REQUESTS_PER_MINUTE", settings["requests_per_minute"])))
    # Visitors without a key share this many questions a day. The default is none.
    open_to_all = RateLimit(int(os.environ.get("OPEN_REQUESTS_PER_DAY", "0")), 86_400)
    recorded = Recorded(Router.load(ROOT / "models" / "2025"))
    registry = CollectorRegistry()
    requests = Counter(
        "gateway_requests_total", "Requests by outcome", ["action"], registry=registry
    )
    dollars = Counter("gateway_cost_dollars_total", "Money spent on models", registry=registry)
    errors = Counter("gateway_errors_total", "Requests that failed", registry=registry)
    seconds = Histogram("gateway_latency_seconds", "Time to answer", ["action"], registry=registry)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        app.state.gateway = gateway or from_environment(config)
        yield
        await app.state.gateway.provider.close()
        app.state.gateway.store.close()

    app = FastAPI(title="LLM cost router", version="1.0.0", lifespan=lifespan)

    def guard(request: Request) -> User:
        given = request.headers.get("authorization", "").removeprefix("Bearer ")
        # Every key is compared, in constant time, so the wait tells nothing about the right one.
        found = [u for k, u in users.items() if hmac.compare_digest(given.encode(), k.encode())]
        if users and not found:
            if given or not open_to_all.limit:
                raise HTTPException(401, "Missing or wrong access key")
            if not open_to_all.allow("everyone"):
                raise HTTPException(429, "Today's open questions are used up. Use a recorded one")
        user = found[0] if found else ANYONE
        address = request.client.host if request.client else "unknown"
        if not limiter.allow(f"user {user.name}" if user.name else address):
            raise HTTPException(429, "Too many requests, try again in a minute")
        return user

    def default_plan(plans: dict) -> str:
        """The usual plan, or the cheapest one above it that today's prices allow."""
        usual = settings["default_plan"]
        return min(
            (p for p in plans if float(p) >= usual), key=float, default=max(plans, key=float)
        )

    def pick_plan(request: Request, name: str | None) -> str:
        plans = request.app.state.gateway.router.plans
        plan = name or default_plan(plans)
        if plan not in plans:
            raise HTTPException(422, f"Unknown plan {plan!r}. Choose from {sorted(plans)}")
        return plan

    async def counted(call) -> Answer:
        """Waits for an answer, counts it, and turns failures into web errors."""
        try:
            answer = await call
        except BudgetUsedUp as error:
            raise HTTPException(402, "The monthly budget is used up") from error
        except (ProviderError, Interrupted) as error:
            errors.inc()
            raise HTTPException(502, f"No model could answer ({error})") from error
        requests.labels(answer.action).inc()
        dollars.inc(answer.cost)
        seconds.labels(answer.action).observe(answer.latency_ms / 1000)
        return answer

    def facts(answer: Answer, plan: str) -> dict:
        return {
            "plan": plan,
            "action": answer.action,
            "reason": answer.reason,
            "cost_usd": answer.cost,
            "strong_only_cost_usd": answer.strong_only_cost,
            "latency_ms": round(answer.latency_ms, 1),
        }

    @app.post("/v1/chat/completions", response_model=None)
    async def chat(
        body: ChatRequest, request: Request, user: User = Depends(guard)
    ) -> dict | StreamingResponse:
        name = body.model
        if name not in ("auto", STRONG_PLAN) and not name.startswith("auto-"):
            raise HTTPException(422, 'Use "auto", a plan such as "auto-0.3", or "strong"')
        plan = STRONG_PLAN
        if name != STRONG_PLAN:
            plan = pick_plan(request, name.removeprefix("auto").removeprefix("-") or None)
        ask = partial(
            request.app.state.gateway.answer,
            [m.model_dump() for m in body.messages],
            plan,
            user,
            temperature=body.temperature,
            max_tokens=body.max_tokens,
        )
        if body.stream:
            usage_too = bool(body.stream_options and body.stream_options.include_usage)
            return await stream(ask, name, plan, usage_too)
        answer = await counted(ask())
        return {
            "id": answer.id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": answer.model,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": answer.finish,
                    "message": {"role": "assistant", "content": answer.text},
                }
            ],
            "usage": answer.usage(),
            "router": facts(answer, plan),
        }

    running = set()  # asyncio forgets a task that nobody holds

    async def stream(ask, name: str, plan: str, usage_too: bool) -> StreamingResponse:
        """The same answer as server-sent events. The first piece is awaited here, because a status
        such as 502 can only be sent before the first byte."""
        pieces: asyncio.Queue[str | None] = asyncio.Queue()
        known = {"id": Gateway.new_id(), "created": int(time.time())}
        # A task of its own, so that an answer is still finished and billed if the user hangs up.
        task = asyncio.create_task(counted(ask(on_text=pieces.put_nowait, request_id=known["id"])))
        running.add(task)
        task.add_done_callback(running.discard)
        task.add_done_callback(lambda _: pieces.put_nowait(None))
        first = await pieces.get()
        if first is None:
            await task  # raises if no model could answer

        def event(model: str, choices: list, **more) -> str:
            kind = "chat.completion.chunk"
            data = {**known, "object": kind, "model": model, "choices": choices, **more}
            return f"data: {json.dumps(data)}\n\n"

        def text(content: str, model: str = name) -> str:
            delta = {"role": "assistant", "content": content}
            return event(model, [{"index": 0, "delta": delta, "finish_reason": None}])

        async def events() -> AsyncIterator[str]:
            piece, sent = first, ""
            while piece is not None:
                sent += piece
                yield text(piece)
                piece = await pieces.get()
            try:
                answer = await task
            except HTTPException as error:
                yield f"data: {json.dumps({'error': {'message': error.detail}})}\n\n"
                return
            if not sent.strip():
                yield text(answer.text, answer.model)
            last = {"index": 0, "delta": {}, "finish_reason": answer.finish}
            yield event(answer.model, [last], router=facts(answer, plan))
            if usage_too:
                yield event(answer.model, [], usage=answer.usage())
            yield "data: [DONE]\n\n"

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return StreamingResponse(events(), media_type="text/event-stream", headers=headers)

    @app.post("/v1/route", dependencies=[Depends(guard)])
    def route(body: RouteRequest, request: Request) -> dict:
        """The first decision on its own, without calling any model."""
        plan = pick_plan(request, body.plan)
        return {"plan": plan, **request.app.state.gateway.router.before(body.prompt, plan).__dict__}

    @app.post("/v1/check", dependencies=[Depends(guard)])
    def check(body: CheckRequest, request: Request) -> dict:
        """The second decision on its own, for replies the caller already has."""
        plan = pick_plan(request, body.plan)
        decision = request.app.state.gateway.router.after(
            body.prompt, body.cheap_reply, body.second_reply, plan
        )
        return {"plan": plan, **decision.__dict__}

    @app.post("/v1/feedback", dependencies=[Depends(guard)])
    def feedback(body: Feedback, request: Request) -> dict:
        if not request.app.state.gateway.store.feedback(body.id, body.correct):
            raise HTTPException(404, "No request has this id")
        return {"saved": True}

    @app.get("/v1/examples")
    def examples() -> dict:
        """Recorded questions and the test results behind them. No model is called."""
        return recorded.overview()

    @app.get("/v1/examples/{name}")
    async def example(name: str, plan: str = str(settings["default_plan"])) -> dict:
        """The router's decision on a recorded question, with the answers the models gave."""
        if name not in recorded.examples or plan not in recorded.gateway.router.plans:
            raise HTTPException(404, "No such example or plan")
        return await recorded.replay(name, plan)

    @app.get("/v1/stats")
    def stats(request: Request, hours: float = 24) -> dict:
        gateway = request.app.state.gateway
        return {
            **gateway.store.stats(hours),
            "month_cost": gateway.store.spent_this_month(),
            "monthly_budget": gateway.monthly_budget,
            "models": gateway.models.__dict__,
            "default_plan": default_plan(gateway.router.plans),
            "price_gap": gateway.price_gap(),
            "offline_results": gateway.router.info.get("test_results", {}),
            "needs_key": bool(users) and not open_to_all.limit,
        }

    @app.get("/health")
    def health(request: Request) -> dict:
        return {"status": "ok", "plans": sorted(request.app.state.gateway.router.plans)}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> PlainTextResponse:
        return PlainTextResponse(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(Path(__file__).with_name("dashboard.html"))

    return app


def from_environment(config: dict) -> Gateway:
    gateway = build(config)
    gap = gateway.price_gap()
    fitted = gateway.router.use_price_gap(gap) if gap else None
    log.info(
        "the strong model costs %s times the cheap one, plans: %s (%s)",
        f"{gap:.1f}" if gap else "an unknown number of",
        ", ".join(sorted(gateway.router.plans)),
        f"fitted for {fitted} times" if fitted else "main plans",
    )
    return gateway


def build(config: dict) -> Gateway:
    settings = config["gateway"]
    key = os.environ.get("PROVIDER_API_KEY", "")
    if not key:
        raise RuntimeError("Set PROVIDER_API_KEY to the key of your model provider")
    budget = os.environ.get("MONTHLY_BUDGET_USD")
    router = Router.load(Path(os.environ.get("ROUTER_DIR", ROOT / "models" / "2025")))
    router.send_always(set(os.environ.get("ALWAYS_STRONG", "").replace(",", " ").split()))
    return Gateway(
        router,
        ChatProvider(
            os.environ.get("PROVIDER_BASE_URL", "https://api.groq.com/openai/v1"),
            key,
            settings["timeout_seconds"],
            settings["retries"],
        ),
        Store(os.environ.get("TRACE_DB", "traces.db")),
        Models(
            os.environ.get("CHEAP_MODEL", "openai/gpt-oss-20b"),
            os.environ.get("SECOND_MODEL", "openai/gpt-oss-20b"),
            os.environ.get("STRONG_MODEL", "openai/gpt-oss-120b"),
        ),
        settings["prices"],
        Cache(settings["cache_entries"], settings["cache_seconds"]),
        float(budget) if budget else None,
    )
