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

    def handle(self, request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        self.calls.append(model)
        if model in self.broken:
            return httpx.Response(self.broken[model])
        text = self.replies.get(model, f"answer from {model}")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 100},
            },
        )


class FixedRouter:
    """Makes whichever decisions the test asks for."""

    def __init__(self, before: str = "check", after: str = "cheap"):
        self.first, self.second = before, after
        self.plans = {"0.3": None, "0.4": None}
        self.info: dict = {}
        self.seen_second: list = []

    def before(self, prompt, plan):
        return Decision(self.first, 0.0, "test")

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
