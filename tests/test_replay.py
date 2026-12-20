"""Measuring what reuse saves on a chat log."""

from __future__ import annotations

import sys
from pathlib import Path

from llm_gateway.config import Deployment

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from replay import Row, replay

PRICE = Deployment.model_validate(
    {
        "provider": "openai",
        "base_url": "http://unused/",
        "model": "m",
        "input_usd_per_mtok": 1,
        "output_usd_per_mtok": 10,
    }
)


def asked(at: float, text: str, answer: str = "x" * 400) -> Row:
    return Row(at, [{"role": "user", "content": text}], len(answer))


def test_only_exact_repeats_are_saved() -> None:
    result = replay([asked(0, "A" * 40), asked(10, "A" * 40), asked(20, "B" * 40)], PRICE, 3600)
    assert (result.requests, result.reused) == (3, 1)
    each = (10 * 1 + 100 * 10) * 1000  # 10 tokens in and 100 out, in billionths of a dollar
    assert result.saved_nano == each
    assert result.cost_nano == 3 * each


def test_repeats_expire_by_the_logs_own_clock() -> None:
    rows = [asked(0, "A"), asked(7200, "A")]
    assert replay(rows, PRICE, 3600).reused == 0
    assert replay(rows, PRICE, 86_400).reused == 1


def test_rows_are_replayed_in_time_order() -> None:
    assert replay([asked(100, "A"), asked(0, "A")], PRICE, 3600).reused == 1
