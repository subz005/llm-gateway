"""Measures what reusing answers would have saved on a real chat log.

    python scripts/replay.py chats.jsonl --input-price 0.75 --output-price 4.50

Each line of the log is one request:

    {"at": 0, "messages": [...], "answer_chars": 9, "model": "...", "settings": {...}, "finished": true}

The last three are optional. Nothing is sent anywhere. The log goes through the gateway's own matching,
expiry, memory limit and pricing, on the log's own clock.
"""

from __future__ import annotations

import argparse
import heapq
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llm_gateway.config import Deployment
from llm_gateway.reuse import Answer, AnswerCache, fingerprint
from llm_gateway.schemas import ChatRequest

CHARS_PER_TOKEN = 4
TOKENS_PER_SECOND = 50
ASSUMPTIONS = (
    f"Assumes one app sent every request, {CHARS_PER_TOKEN} characters per token, and answers written at "
    f"{TOKENS_PER_SECOND} tokens a second, which can't be reused until they are complete."
)


@dataclass(frozen=True)
class Row:
    at: float
    messages: list[dict[str, str]]
    answer_chars: int
    model: str = "log"
    settings: dict[str, Any] = field(default_factory=dict)
    finished: bool = True


@dataclass
class Result:
    requests: int = 0
    reused: int = 0
    cost_nano: int = 0  # without reuse
    saved_nano: int = 0


def replay(rows: Iterable[Row], price: Deployment, seconds: int) -> Result:
    now = 0.0
    cache = AnswerCache(clock=lambda: now)
    being_written: list[tuple[float, int, str, Answer]] = []
    result = Result()
    for number, row in enumerate(sorted(rows, key=lambda row: row.at)):
        while being_written and being_written[0][0] <= row.at:
            now, _, same, answer = heapq.heappop(being_written)
            cache.put(same, answer, seconds)
        now = row.at
        request = ChatRequest.model_validate({**row.settings, "model": row.model, "messages": row.messages})
        tokens_in = sum(len(message.text()) for message in request.messages) // CHARS_PER_TOKEN
        tokens_out = row.answer_chars // CHARS_PER_TOKEN
        cost = price.cost_nano(tokens_in, tokens_out)
        result.requests += 1
        result.cost_nano += cost
        same = fingerprint("app", request)
        if earlier := cache.get(same):
            result.reused += 1
            result.saved_nano += min(cost, earlier.cost_nano)
        elif row.finished and row.answer_chars:
            answer = Answer("log", b"x" * row.answer_chars, cost)
            heapq.heappush(being_written, (row.at + tokens_out / TOKENS_PER_SECOND, number, same, answer))
    return result


def describe(result: Result, hours: int) -> str:
    share = result.reused / max(result.requests, 1)
    saved = result.saved_nano / max(result.cost_nano, 1)
    return (
        f"answers kept {hours:>2} h: {result.reused:,} of {result.requests:,} requests reused ({share:.1%}), "
        f"${result.saved_nano / 1e9:,.2f} of ${result.cost_nano / 1e9:,.2f} saved ({saved:.1%})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("log", type=Path)
    parser.add_argument("--input-price", required=True, help="dollars per million tokens")
    parser.add_argument("--output-price", required=True, help="dollars per million tokens")
    options = parser.parse_args()
    price = Deployment.model_validate(
        {
            "provider": "openai",
            "base_url": "http://unused/",
            "model": "log",
            "input_usd_per_mtok": options.input_price,
            "output_usd_per_mtok": options.output_price,
        }
    )
    with options.log.open(encoding="utf-8") as lines:
        rows = [Row(**json.loads(line)) for line in lines]
    for hours in (1, 24):
        print(describe(replay(rows, price, hours * 3600), hours))
    print(ASSUMPTIONS)


if __name__ == "__main__":
    main()
