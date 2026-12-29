"""A pretend model provider, so the tests run offline and cost nothing."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from llm_router.bundle import Decision, Router
from llm_router.config import ROOT
from llm_router.gateway.app import create_app
from llm_router.gateway.providers import ChatProvider
from llm_router.gateway.service import Cache, Gateway, Models
from llm_router.gateway.store import Store

MODELS = Models("cheap", "second", "strong")
PRICES = {"cheap": [1.0, 1.0], "second": [0.5, 0.5], "strong": [20.0, 20.0]}


class FakeProvider:
    """Answers with the model's name, and records every call. `broken` models return an error."""

    def __init__(self):
        self.calls: list[str] = []
        self.broken: dict[str, int] = {}
        self.replies: dict[str, str] = {}
        self.finish = "stop"
        self.streamed: list[str] = []  # models that were asked to send their answer in pieces
        self.hang_up = False  # break the connection after the first piece

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        model = body["model"]
        self.calls.append(model)
        if model in self.broken:
            return httpx.Response(self.broken[model])
        text = self.replies.get(model, f"answer from {model}")
        if body.get("stream"):
            self.streamed.append(model)
            return httpx.Response(200, content=self.pieces(text))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": text}, "finish_reason": self.finish}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 100},
            },
        )

    async def pieces(self, text: str):
        def line(**data) -> bytes:
            return f"data: {json.dumps(data)}\n\n".encode()

        for word in text.split(" "):
            yield line(choices=[{"delta": {"content": word + " "}, "finish_reason": None}])
            if self.hang_up:
                raise httpx.ReadError("gone")
        yield line(choices=[{"delta": {}, "finish_reason": self.finish}])
        yield line(choices=[], usage={"prompt_tokens": 100, "completion_tokens": 100})
        yield b"data: [DONE]\n\n"


class FixedRouter:
    """Makes whichever decisions the test asks for."""

    def __init__(self, before: str = "check", after: str = "cheap"):
        self.first, self.second = before, after
        self.plans = {"0.3": None, "0.4": None}
        self.info: dict = {}
        self.seen_second: list = []

    def before(self, prompt, plan):
        return Decision(self.first, 0.0, "test")

    def asks_second(self, prompt):
        return prompt != "no options here"

    def after(self, prompt, cheap, second, plan):
        self.seen_second.append(second)
        return Decision(self.second, 0.0, "test")


@pytest.fixture
def fake():
    return FakeProvider()


@pytest.fixture
def build(fake, tmp_path):
    """Returns a function that makes a test client for a chosen router and settings."""
    opened = []

    def make(router=None, access_key="", budget=None):
        provider = ChatProvider(
            "http://models", "key", 5, 1, httpx.MockTransport(fake.handle), wait=0
        )
        gateway = Gateway(
            router or FixedRouter(),
            provider,
            Store(str(tmp_path / "traces.db")),
            MODELS,
            PRICES,
            Cache(10, 60),
            budget,
        )
        client = TestClient(create_app(gateway, access_key))
        client.__enter__()
        opened.append(client)
        return client

    yield make
    for client in opened:
        client.__exit__(None, None, None)


@pytest.fixture(scope="session", params=["2023", "2025"])
def trained(request):
    return Router.load(ROOT / "models" / request.param)
