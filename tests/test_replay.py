"""Measuring what reuse saves on a chat log."""

from __future__ import annotations

import sys
from pathlib import Path

from llm_gateway.config import Deployment

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from replay import Row, describe, replay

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


def test_an_answer_still_being_written_cannot_be_reused() -> None:
    long_answer = "x" * 4000  # 1,000 tokens, so 20 seconds at 50 tokens a second
    assert replay([asked(0, "A", long_answer), asked(19, "A", long_answer)], PRICE, 3600).reused == 0
    assert replay([asked(0, "A", long_answer), asked(21, "A", long_answer)], PRICE, 3600).reused == 1


def test_other_models_and_settings_are_not_repeats() -> None:
    question = [{"role": "user", "content": "A"}]
    rows = [
        Row(0, question, 4, model="big"),
        Row(10, question, 4, model="small"),
        Row(20, question, 4, model="small", settings={"temperature": 0.5}),
    ]
    assert replay(rows, PRICE, 3600).reused == 0


def test_empty_and_unfinished_answers_are_not_kept() -> None:
    assert replay([asked(0, "A", ""), asked(10, "A", "")], PRICE, 3600).reused == 0
    cut_off = Row(0, [{"role": "user", "content": "A"}], 4, finished=False)
    assert replay([cut_off, asked(10, "A")], PRICE, 3600).reused == 0


def test_an_empty_log_is_reported_not_crashed_on() -> None:
    assert "0 of 0" in describe(replay([], PRICE, 3600), 1)


def test_rows_are_replayed_in_time_order() -> None:
    assert replay([asked(100, "A"), asked(0, "A")], PRICE, 3600).reused == 1
