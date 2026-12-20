"""The load generator behind the benchmark."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from fakes import FakeProvider, Server

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from load import measure


def test_load_counts_real_answers(servers: Callable[[Any], Server]) -> None:
    provider = FakeProvider()
    port = servers(provider.app()).port
    sample = asyncio.run(measure(port, "k", 2, 0.5))
    assert sample.per_second > 0
    assert 0 < sample.median_ms <= sample.p95_ms
    assert len(provider.calls) == pytest.approx(sample.per_second * 0.5, rel=0.1)
    assert provider.headers[0]["authorization"] == "Bearer k"


def test_load_refuses_errors(servers: Callable[[Any], Server]) -> None:
    port = servers(FakeProvider(statuses=[500]).app()).port
    with pytest.raises(RuntimeError, match="500"):
        asyncio.run(measure(port, "k", 1, 0.5))
