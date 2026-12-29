"""Calls to language models over the chat-completions API, with timeouts and retries."""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import Callable
from dataclasses import dataclass

import httpx

RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


class ProviderError(Exception):
    """The model could not be reached, or refused, after every retry."""


class Interrupted(Exception):
    """The connection broke after a part of the answer was already passed on to the user. Another
    model can't take over then, because its answer would not continue the first one."""


@dataclass(frozen=True)
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    finish: str = "stop"  # "length" when the model was cut off at max_tokens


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

    async def chat(
        self,
        model: str,
        messages: list[dict],
        on_text: Callable[[str], None] | None = None,
        **options,
    ) -> Reply:
        """The whole answer. With `on_text`, each piece is also handed over when it arrives."""
        body = {"model": model, "messages": messages, **options}
        problem = "no attempt made"
        for attempt in range(self.retries + 1):
            if attempt:
                # Growing, slightly random waits stop many clients retrying at the same moment.
                await asyncio.sleep(self.wait * 2 ** (attempt - 1) * (1 + random.random() / 4))
            try:
                if on_text:
                    status, reply = await self._stream(body, on_text)
                else:
                    response = await self.client.post("/chat/completions", json=body)
                    status = response.status_code
                    reply = self._read(response) if status == 200 else None
            except httpx.HTTPError as error:
                problem = type(error).__name__
                continue
            if reply:
                return reply
            problem = f"HTTP {status}"
            if status not in RETRY_STATUS:
                break
        raise ProviderError(f"{model}: {problem}")

    async def _stream(self, body: dict, on_text: Callable[[str], None]) -> tuple[int, Reply | None]:
        """Server-sent events: one `data:` line of JSON per piece, the bill in one of the last."""
        body = {**body, "stream": True, "stream_options": {"include_usage": True}}
        pieces, usage, finish = [], {}, "stop"
        try:
            async with self.client.stream("POST", "/chat/completions", json=body) as response:
                if response.status_code != 200:
                    return response.status_code, None
                async for line in response.aiter_lines():
                    data = line.removeprefix("data:").strip()
                    if not line.startswith("data:") or data == "[DONE]":
                        continue
                    event = json.loads(data)
                    usage = event.get("usage") or usage
                    for choice in event.get("choices", [])[:1]:
                        finish = choice.get("finish_reason") or finish
                        if text := (choice.get("delta") or {}).get("content"):
                            pieces.append(text)
                            on_text(text)
        except (httpx.HTTPError, ValueError) as error:
            if pieces:
                raise Interrupted(f"{body['model']}: {type(error).__name__}") from error
            if isinstance(error, ValueError):
                raise ProviderError(f"unreadable response: {type(error).__name__}") from error
            raise
        tokens = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        return 200, Reply("".join(pieces), *tokens, finish)

    @staticmethod
    def _read(response: httpx.Response) -> Reply:
        try:
            data = response.json()
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise ProviderError(f"unreadable response: {type(error).__name__}") from error
        usage = data.get("usage") or {}
        return Reply(
            text,
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
            choice.get("finish_reason") or "stop",
        )

    async def close(self) -> None:
        await self.client.aclose()
