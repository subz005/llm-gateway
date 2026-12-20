"""Measures the time the gateway adds, by calling an instant fake provider directly and through it.

    python scripts/benchmark.py
    python scripts/benchmark.py --against ../older-checkout

The second form also measures another checkout of this repository. Rounds alternate between the versions,
so that a laptop slowing down or speeding up affects both. Everything runs on this machine, in separate
processes. Takes about a minute.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
ADMIN_KEY = "benchmark-admin-key"
PROVIDER_PORT = 18765
ROUNDS = 5
SECONDS = 2


def serve_provider() -> None:
    import uvicorn

    from fakes import FakeProvider

    uvicorn.run(FakeProvider().app(), port=PROVIDER_PORT, log_level="error")


def serve_gateway(source: Path, port: int, database: str) -> None:
    import uvicorn

    import llm_gateway
    from llm_gateway.app import create_app
    from llm_gateway.config import GatewayConfig

    if not Path(llm_gateway.__file__).is_relative_to(source):
        raise RuntimeError(f"measuring the wrong version: {llm_gateway.__file__}")
    fake = {
        "provider": "openai",
        "base_url": f"http://127.0.0.1:{PROVIDER_PORT}/v1/",
        "model": "fake",
        "input_usd_per_mtok": 1,
        "output_usd_per_mtok": 1,
    }
    config = GatewayConfig.model_validate(
        {"database": database, "deployments": {"fake": fake}, "routes": {"fake": {"deployments": ["fake"]}}}
    )
    uvicorn.run(create_app(config, ADMIN_KEY), port=port, log_level="error")


def start(checkout: Path, *arguments: str) -> subprocess.Popen[bytes]:
    paths = os.pathsep.join([str(checkout / "src"), str(ROOT / "tests"), str(ROOT / "scripts")])
    command = [sys.executable, str(Path(__file__).resolve()), *arguments]
    return subprocess.Popen(command, env=os.environ | {"PYTHONPATH": paths})


async def wait_until_up(port: int) -> None:
    for _ in range(300):
        try:
            _, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.close()
            return
        except OSError:
            await asyncio.sleep(0.1)
    raise RuntimeError(f"nothing came up on port {port}")


async def compare(versions: dict[str, tuple[int, str]]) -> None:
    from load import Sample, measure

    results: dict[tuple[int, str], list[Sample]] = {}
    for port, key in versions.values():
        await wait_until_up(port)
        await measure(port, key, 4, 1)  # warm up
    for round_number in range(ROUNDS):
        order = list(versions) if round_number % 2 == 0 else list(reversed(versions))
        for workers in (1, 16):
            for name in order:
                port, key = versions[name]
                results.setdefault((workers, name), []).append(await measure(port, key, workers, SECONDS))

    print(f"Median of {ROUNDS} runs, with the lowest and highest in brackets\n")
    print(f"{'parallel':>8}  {'':<8} {'median ms':>20} {'p95 ms':>8} {'requests per second':>24}")
    for workers in (1, 16):
        for name in versions:
            samples = results[workers, name]
            times = [s.median_ms for s in samples]
            rates = [s.per_second for s in samples]
            p95 = statistics.median(s.p95_ms for s in samples)
            spread = f"{statistics.median(times):.1f} ({min(times):.1f} to {max(times):.1f})"
            speed = f"{statistics.median(rates):.0f} ({min(rates):.0f} to {max(rates):.0f})"
            print(f"{workers:>8}  {name:<8} {spread:>20} {p95:>8.1f} {speed:>24}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--against", type=Path, help="another checkout of this repository")
    parser.add_argument("--serve", nargs="*", help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.serve == ["provider"]:
        return serve_provider()
    if options.serve:
        source, port, database = options.serve
        return serve_gateway(Path(source), int(port), database)

    from llm_gateway.store import Store

    checkouts = {"gateway": ROOT}
    if options.against:
        checkouts = {"before": options.against.resolve(), "after": ROOT}
    versions = {"direct": (PROVIDER_PORT, "none")}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        servers = [start(ROOT, "--serve", "provider")]
        try:
            for offset, (name, checkout) in enumerate(checkouts.items(), start=1):
                database = str(Path(folder) / f"{name}.db")
                store = Store(database)
                _, key = store.create_key("bench", rpm=10**7, tpm=2 * 10**9, budget_nano=10**15)
                store.close()
                port = PROVIDER_PORT + offset
                servers.append(start(checkout, "--serve", str(checkout / "src"), str(port), database))
                versions[name] = (port, key)
            asyncio.run(compare(versions))
        finally:
            for server in servers:
                server.terminate()
                server.wait()


if __name__ == "__main__":
    main()
