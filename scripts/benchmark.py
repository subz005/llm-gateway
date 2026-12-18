"""Measures the time the gateway adds, by calling an instant fake provider directly and through it.

    python scripts/benchmark.py

Takes about 30 seconds. Everything runs on this machine, in separate processes.
"""

from __future__ import annotations

import asyncio
import multiprocessing
import statistics
import sys
import tempfile
import time
from pathlib import Path

import httpx
import uvicorn

sys.path.insert(0, str(Path(__file__).parent.parent / "tests"))

from fakes import FakeProvider
from llm_gateway.app import create_app
from llm_gateway.config import GatewayConfig
from llm_gateway.store import Store

ADMIN_KEY = "benchmark-admin-key"
PROVIDER_PORT, GATEWAY_PORT = 18765, 18766


def run_provider() -> None:
    uvicorn.run(FakeProvider().app(), port=PROVIDER_PORT, log_level="error")


def make_config(database: str) -> GatewayConfig:
    fake = {
        "provider": "openai",
        "base_url": f"http://127.0.0.1:{PROVIDER_PORT}/v1/",
        "model": "fake",
        "input_usd_per_mtok": 1,
        "output_usd_per_mtok": 1,
    }
    return GatewayConfig.model_validate(
        {"database": database, "deployments": {"fake": fake}, "routes": {"fake": {"deployments": ["fake"]}}}
    )


def run_gateway(database: str) -> None:
    uvicorn.run(create_app(make_config(database), ADMIN_KEY), port=GATEWAY_PORT, log_level="error")


async def measure(port: int, key: str, workers: int, seconds: float) -> tuple[float, float, float]:
    """Return median ms, 95th percentile ms and requests per second."""
    body = {"model": "fake", "messages": [{"role": "user", "content": "Hi"}]}
    timings: list[float] = []
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
        end = time.perf_counter() + seconds

        async def worker() -> None:
            while time.perf_counter() < end:
                start = time.perf_counter()
                response = await client.post(
                    "/v1/chat/completions", json=body, headers={"authorization": f"Bearer {key}"}
                )
                response.raise_for_status()
                timings.append((time.perf_counter() - start) * 1000)

        await asyncio.gather(*(worker() for _ in range(workers)))
    return statistics.median(timings), statistics.quantiles(timings, n=20)[18], len(timings) / seconds


async def wait_until_up(port: int) -> None:
    async with httpx.AsyncClient() as client:
        for _ in range(200):
            try:
                await client.get(f"http://127.0.0.1:{port}/")
                return
            except httpx.TransportError:
                await asyncio.sleep(0.1)
    raise RuntimeError(f"nothing came up on port {port}")


async def main() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        database = str(Path(folder) / "bench.db")
        store = Store(database)
        _, key = store.create_key("bench", rpm=10_000_000, tpm=2_000_000_000, budget_nano=10**15)
        store.close()
        servers = [
            multiprocessing.Process(target=run_provider, daemon=True),
            multiprocessing.Process(target=run_gateway, args=(database,), daemon=True),
        ]
        for server in servers:
            server.start()
        try:
            for port in (PROVIDER_PORT, GATEWAY_PORT):
                await wait_until_up(port)
                await measure(port, key, 4, 1)  # warm up
            print(f"{'parallel':>8} {'':>8} {'median':>10} {'p95':>10} {'per second':>11}")
            for workers in (1, 16):
                for name, port in (("direct", PROVIDER_PORT), ("gateway", GATEWAY_PORT)):
                    median, p95, rate = await measure(port, key, workers, 5)
                    print(f"{workers:>8} {name:>8} {median:>7.1f} ms {p95:>7.1f} ms {rate:>11.0f}")
        finally:
            for server in servers:
                server.terminate()
                server.join()


if __name__ == "__main__":
    asyncio.run(main())
