"""Measure the gateway's own delay under load, with pretend models that answer instantly.

Usage: python scripts/11_load_test.py [requests per level]
Starts one server process and sends requests at several levels of concurrency. The model
provider is a local stub, so the numbers are the router's overhead, not the models' speed.
"""

import asyncio
import json
import multiprocessing
import os
import random
import sys
import tempfile
import time

import httpx
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI

from llm_router.config import ROOT, load_config

STUB_PORT, PORT = 8101, 8100


def stub() -> None:
    app = FastAPI()

    @app.post("/chat/completions")
    async def chat() -> dict:
        return {
            "choices": [{"message": {"content": random.choice(["The answer is A", "B", "42"])}}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 50},
        }

    uvicorn.run(app, port=STUB_PORT, log_level="error")


def gateway(folder: str) -> None:
    os.environ |= {
        "PROVIDER_BASE_URL": f"http://127.0.0.1:{STUB_PORT}",
        "PROVIDER_API_KEY": "none",
        "TRACE_DB": f"{folder}/traces.db",
        "REQUESTS_PER_MINUTE": "1000000",
        "GATEWAY_KEY": "",
        # A price gap at which answers are checked, because that is the slow path.
        "CHEAP_MODEL": "openai/gpt-oss-20b",
        "SECOND_MODEL": "openai/gpt-oss-120b",
        "STRONG_MODEL": "qwen/qwen3.8-27b",
    }
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from llm_router.gateway.app import create_app

    sys.stderr = open(os.devnull, "w")
    uvicorn.run(create_app(), port=PORT, log_level="error")


async def level(client: httpx.AsyncClient, prompts: list[str], users: int, path: str) -> dict:
    waits, failed, queue = [], 0, iter(prompts)

    async def user() -> None:
        nonlocal failed
        for text in queue:
            body = (
                {"prompt": text}
                if path.endswith("route")
                else {"model": "auto", "messages": [{"role": "user", "content": text}]}
            )
            start = time.perf_counter()
            response = await client.post(path, json=body)
            waits.append(1000 * (time.perf_counter() - start))
            failed += response.status_code != 200

    start = time.perf_counter()
    await asyncio.gather(*(user() for _ in range(users)))
    p50, p95, p99 = np.percentile(waits, [50, 95, 99])
    return {
        "path": path,
        "users": users,
        "requests": len(waits),
        "failed": failed,
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "requests_per_second": len(waits) / (time.perf_counter() - start),
    }


async def measure(count: int) -> list[dict]:
    table = pd.read_parquet(
        f"{load_config()['data']['dir']}/table.parquet", columns=["prompt", "split"]
    )
    prompts = table.loc[table["split"] == "test", "prompt"].drop_duplicates().tolist()
    random.Random(0).shuffle(prompts)
    rows = []
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}", timeout=60) as client:
        for _ in range(100):
            try:
                await client.get("/health")
                break
            except httpx.HTTPError:
                await asyncio.sleep(0.1)
        await level(client, prompts[-50:], 5, "/v1/route")  # warm up
        for path in ("/v1/route", "/v1/chat/completions"):
            for users in (1, 10, 50):
                # New prompts each time, so the cache does not flatter the result.
                batch, prompts = prompts[:count], prompts[count:]
                rows.append(await level(client, batch, users, path))
                print({k: round(v, 1) if isinstance(v, float) else v for k, v in rows[-1].items()})
    return rows


def main() -> None:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    with tempfile.TemporaryDirectory() as folder:
        servers = [
            multiprocessing.Process(target=stub),
            multiprocessing.Process(target=gateway, args=(folder,)),
        ]
        for server in servers:
            server.start()
        try:
            rows = asyncio.run(measure(count))
            with open(f"/proc/{servers[1].pid}/status") as status:
                memory = next(int(x.split()[1]) / 1024 for x in status if x.startswith("VmHWM"))
        finally:
            for server in servers:
                server.terminate()
    output = {
        "machine": f"{os.cpu_count()} CPU cores, one server process",
        "peak_memory_mb": memory,
        "levels": rows,
    }
    (ROOT / "results" / "load_test.json").write_text(json.dumps(output, indent=2))
    print("peak memory", round(memory), "MB")


if __name__ == "__main__":
    main()
