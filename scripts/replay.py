"""Measures what reusing answers would have saved on a real chat log.

    python scripts/replay.py chats.jsonl --input-price 0.75 --output-price 4.50

Each line of the log is one request: {"at": seconds, "messages": [...], "answer_chars": 123}. Nothing is sent
anywhere. The log goes through the gateway's own matching, expiry, memory limit and pricing, on the log's
own clock, as if every request came from one app. Tokens are counted as characters divided by four.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from llm_gateway.config import Deployment
from llm_gateway.reuse import Answer, AnswerCache, fingerprint
from llm_gateway.schemas import ChatRequest


@dataclass(frozen=True)
class Row:
    at: float
    messages: list[dict[str, str]]
    answer_chars: int


@dataclass
class Result:
    requests: int = 0
    reused: int = 0
    cost_nano: int = 0  # without reuse
    saved_nano: int = 0


def replay(rows: Iterable[Row], price: Deployment, seconds: int) -> Result:
    now = 0.0
    cache = AnswerCache(clock=lambda: now)
    result = Result()
    for row in sorted(rows, key=lambda row: row.at):
        now = row.at
        request = ChatRequest.model_validate({"model": "log", "messages": row.messages})
        tokens_in = sum(len(message.text()) for message in request.messages) // 4
        cost = price.cost_nano(tokens_in, row.answer_chars // 4)
        result.requests += 1
        result.cost_nano += cost
        same = fingerprint("app", request)
        if earlier := cache.get(same):
            result.reused += 1
            result.saved_nano += min(cost, earlier.cost_nano)
        else:
            cache.put(same, Answer("log", b"x" * row.answer_chars, cost), seconds)
    return result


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
        result = replay(rows, price, hours * 3600)
        print(
            f"answers kept {hours:>2} h: {result.reused:,} of {result.requests:,} requests reused "
            f"({result.reused / result.requests:.1%}), ${result.saved_nano / 1e9:,.2f} of "
            f"${result.cost_nano / 1e9:,.2f} saved ({result.saved_nano / result.cost_nano:.1%})"
        )


if __name__ == "__main__":
    main()
