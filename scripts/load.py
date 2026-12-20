"""A small HTTP load generator on plain sockets.

A full HTTP client would be busier than the gateway it is measuring.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Sample:
    median_ms: float
    p95_ms: float
    per_second: float


async def measure(port: int, key: str, workers: int, seconds: float) -> Sample:
    """Send the same chat request over and over, with one open connection per worker."""
    body = json.dumps({"model": "fake", "messages": [{"role": "user", "content": "Hi"}]}).encode()
    request = (
        f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
    ).encode() + body
    timings: list[float] = []
    started = time.perf_counter()

    async def worker() -> None:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            while time.perf_counter() < started + seconds:
                sent = time.perf_counter()
                writer.write(request)
                await _read_answer(reader)
                timings.append((time.perf_counter() - sent) * 1000)
        finally:
            writer.close()

    await asyncio.gather(*(worker() for _ in range(workers)))
    elapsed = time.perf_counter() - started
    return Sample(statistics.median(timings), statistics.quantiles(timings, n=20)[18], len(timings) / elapsed)


async def _read_answer(reader: asyncio.StreamReader) -> None:
    head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1").split("\r\n")
    status = int(head[0].split()[1])
    headers = {
        name.lower(): value.strip() for name, _, value in (line.partition(":") for line in head[1:] if line)
    }
    await reader.readexactly(int(headers["content-length"]))
    if status != 200:
        raise RuntimeError(f"the server answered {status}")
