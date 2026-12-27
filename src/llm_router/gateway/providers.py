"""Calls to language models over the chat-completions API, with timeouts and retries."""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass

import httpx

RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


class ProviderError(Exception):
    """The model could not be reached, or refused, after every retry."""


@dataclass(frozen=True)
class Reply:
    text: str
    input_tokens: int
    output_tokens: int


class ChatProvider:
    """Any service that speaks the chat-completions format: Groq, OpenRouter, vLLM and others."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: float,
        retries: int,
        transport: httpx.AsyncBaseTransport | None = None,
        wait: float = 0.5,
    ):
        self.client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            transport=transport,
            headers={"Authorization": f"Bearer {api_key}"},
        )
        self.retries, self.wait = retries, wait

    async def chat(self, model: str, messages: list[dict], **options) -> Reply:
        body = {"model": model, "messages": messages, **options}
        problem = "no attempt made"
        for attempt in range(self.retries + 1):
            if attempt:
                # Growing, slightly random waits stop many clients retrying at the same moment.
                await asyncio.sleep(self.wait * 2 ** (attempt - 1) * (1 + random.random() / 4))
            try:
                response = await self.client.post("/chat/completions", json=body)
            except httpx.HTTPError as error:
                problem = type(error).__name__
                continue
            if response.status_code == 200:
                return self._read(response)
            problem = f"HTTP {response.status_code}"
            if response.status_code not in RETRY_STATUS:
                break
        raise ProviderError(f"{model}: {problem}")

    @staticmethod
    def _read(response: httpx.Response) -> Reply:
        try:
            data = response.json()
            text = data["choices"][0]["message"].get("content") or ""
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise ProviderError(f"unreadable response: {type(error).__name__}") from error
        usage = data.get("usage") or {}
        return Reply(text, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))

    async def close(self) -> None:
        await self.client.aclose()
