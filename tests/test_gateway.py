"""The whole gateway over real HTTP, against fake providers."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from prometheus_client.parser import text_string_to_metric_families

from conftest import ADMIN_KEY, World
from fakes import Server
from llm_gateway.app import create_app
from llm_gateway.cli import main
from llm_gateway.store import RequestRecord, Store


def read_stream(world: World, key: dict[str, str], model: str = "smart", **options: Any) -> list[Any]:
    body = {"model": model, "messages": [{"role": "user", "content": "Hi"}], "stream": True, **options}
    with world.client.stream("POST", "/v1/chat/completions", json=body, headers=key) as response:
        assert response.status_code == 200, response.read()
        data = [line.removeprefix("data: ") for line in response.iter_lines() if line]
    return [item if item == "[DONE]" else json.loads(item) for item in data]


def text_of(events: list[Any]) -> str:
    parts = []
    for event in events:
        if event != "[DONE]" and event.get("choices"):
            parts.append(event["choices"][0]["delta"].get("content") or "")
    return "".join(parts)


def wait_for(check: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 5
    while not check():
        assert time.monotonic() < deadline, "condition was not met in time"
        time.sleep(0.02)


def raise_disk_full(*_: object) -> None:
    raise sqlite3.OperationalError("database or disk is full")


def outcomes(world: World) -> list[str]:
    return [f"{a['deployment']}:{a['outcome']}" for a in world.ledger()[0]["attempts"]]


# Access


@pytest.mark.parametrize("header", [{}, {"authorization": "Bearer wrong"}, {"authorization": "Basic abc"}])
def test_requests_need_a_valid_key(world: World, header: dict[str, str]) -> None:
    response = world.chat(header)
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"
    assert world.primary.calls == []


def test_revoked_keys_stop_working(world: World) -> None:
    key = world.new_key()
    assert world.chat(key).status_code == 200
    key_id = world.keys()[0]["id"]
    assert world.admin("DELETE", f"/keys/{key_id}").status_code == 204
    assert world.chat(key).status_code == 401
    assert world.admin("DELETE", f"/keys/{key_id}").status_code == 404


def test_keys_can_be_limited_to_some_routes(world: World) -> None:
    key = world.new_key(routes=["primary-only"])
    assert world.chat(key, "primary-only").status_code == 200
    assert world.chat(key, "smart").status_code == 403
    models = world.client.get("/v1/models", headers=key).json()
    assert [m["id"] for m in models["data"]] == ["primary-only"]


def test_client_keys_do_not_open_the_admin_api(world: World) -> None:
    key = world.new_key()
    for path in ("/keys", "/requests", "/usage", "/deployments"):
        assert world.client.get(f"/admin{path}", headers=key).status_code == 401
        assert world.client.get(f"/admin{path}").status_code == 401


# Requests


def test_a_plain_request(world: World) -> None:
    response = world.chat(world.new_key(), temperature=0.2)
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "Hello there"
    assert response.headers["x-gateway-deployment"] == "primary"
    sent = world.primary.calls[0]
    assert sent["model"] == "big"
    assert sent["max_tokens"] == 100  # the default is always sent, so cost has a ceiling
    assert sent["temperature"] == 0.2
    assert world.primary.headers[0]["authorization"] == "Bearer sk-primary"


def test_max_tokens_is_capped(world: World) -> None:
    world.chat(world.new_key(), max_tokens=100_000)
    assert world.primary.calls[0]["max_tokens"] == 500


@pytest.mark.parametrize(
    ("options", "status", "code"),
    [
        ({"model": "nope"}, 404, "model_not_found"),
        ({"messages": []}, 400, "invalid_request"),
        ({"made_up_option": 1}, 400, "invalid_request"),
        ({"n": 3}, 400, "invalid_request"),
        ({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}, 400, "invalid_request"),
        ({"response_format": {"type": "json_object"}}, 400, "unsupported_feature"),
    ],
)
def test_bad_requests_never_reach_a_provider(
    world: World, options: dict[str, Any], status: int, code: str
) -> None:
    response = world.chat(world.new_key(), **options)
    assert (response.status_code, response.json()["error"]["code"]) == (status, code)
    assert world.primary.calls == []


def test_oversized_bodies_are_refused(world: World) -> None:
    response = world.chat(world.new_key(), messages=[{"role": "user", "content": "x" * 5_000_000}])
    assert response.status_code == 413


def test_requests_with_tools_only_go_where_tools_work(world: World) -> None:
    world.primary.statuses = [500, 500]
    tool = {"type": "function", "function": {"name": "f", "parameters": {}}}
    assert world.chat(world.new_key(), tools=[tool]).status_code == 503
    assert world.backup.calls == []


# Failover


def test_one_hiccup_is_retried_on_the_same_deployment(world: World) -> None:
    world.primary.statuses = [503]
    response = world.chat(world.new_key())
    assert response.headers["x-gateway-deployment"] == "primary"
    assert response.headers["x-gateway-attempts"] == "2"


def test_a_failing_provider_is_replaced(world: World) -> None:
    world.primary.statuses = [500, 500]
    response = world.chat(world.new_key())
    assert response.json()["choices"][0]["message"]["content"] == "Backup here!"
    assert outcomes(world) == ["primary:http_500", "primary:http_500", "backup:ok"]


def test_a_slow_provider_is_replaced(world: World) -> None:
    world.primary.delay = 2
    assert world.chat(world.new_key()).headers["x-gateway-deployment"] == "backup"


def test_rate_limited_provider_is_left_alone_for_as_long_as_it_asked(world: World) -> None:
    world.primary.statuses = [429]
    world.primary.retry_after = "60"
    key = world.new_key()
    assert world.chat(key).headers["x-gateway-deployment"] == "backup"
    assert world.chat(key).headers["x-gateway-deployment"] == "backup"
    assert len(world.primary.calls) == 1


def test_wrong_credentials_fail_over_without_a_retry(world: World) -> None:
    world.primary.statuses = [401]
    assert world.chat(world.new_key()).headers["x-gateway-deployment"] == "backup"
    assert len(world.primary.calls) == 1


def test_a_request_the_provider_rejects_is_not_tried_elsewhere(world: World) -> None:
    world.primary.statuses = [400]
    response = world.chat(world.new_key())
    assert response.status_code == 400
    assert response.json()["error"]["message"] == "fake 400"
    assert world.backup.calls == []


def test_all_providers_down(world: World) -> None:
    world.primary.statuses = [500] * 2
    world.backup.statuses = [500] * 2
    response = world.chat(world.new_key())
    assert response.status_code == 503
    assert "retry-after" in response.headers
    row = world.ledger()[0]
    assert (row["status"], row["cost_usd"], row["deployment"]) == (503, 0, None)


def test_all_providers_rate_limited(world: World) -> None:
    world.primary.statuses, world.backup.statuses = [429], [429]
    assert world.chat(world.new_key()).status_code == 429


def test_breaker_skips_a_dead_provider_then_recovers(world: World) -> None:
    key = world.new_key()
    world.primary.statuses = [500] * 3
    world.chat(key)
    world.chat(key)  # the third failure opens the breaker
    assert len(world.primary.calls) == 3
    world.chat(key)
    assert len(world.primary.calls) == 3
    assert outcomes(world) == ["primary:skipped_unhealthy", "backup:ok"]
    states = {d["name"]: d["state"] for d in world.admin("GET", "/deployments").json()["deployments"]}
    assert states["primary"] == "open"
    time.sleep(0.55)
    assert world.chat(key).headers["x-gateway-deployment"] == "primary"


# Streaming


def test_streaming(world: World) -> None:
    events = read_stream(world, world.new_key())
    assert text_of(events) == "Hello there"
    assert events[-1] == "[DONE]"
    assert all("usage" not in e for e in events[:-1])  # the client did not ask for it
    row = world.ledger()[0]
    assert (row["input_tokens"], row["output_tokens"], row["usage_estimated"]) == (10, 2, False)


def test_usage_chunk_is_passed_on_when_asked_for(world: World) -> None:
    events = read_stream(world, world.new_key(), stream_options={"include_usage": True})
    assert events[-2]["usage"]["prompt_tokens"] == 10


def test_stream_fails_over_before_the_first_word(world: World) -> None:
    world.primary.break_after = 0
    assert text_of(read_stream(world, world.new_key())) == "Backup here!"


def test_stream_fails_over_when_the_first_word_is_late(world: World) -> None:
    world.primary.delay = 1
    assert text_of(read_stream(world, world.new_key())) == "Backup here!"


def test_stream_that_breaks_midway_ends_with_an_error(world: World) -> None:
    world.primary.break_after = 1
    events = read_stream(world, world.new_key())
    assert text_of(events[:-1]) == "Hello"
    assert events[-1]["error"]["code"] == "broken_stream"
    assert world.backup.calls == []  # splicing a second answer on would be worse
    row = world.ledger()[0]
    assert row["outcome"] == "broken_stream"
    assert row["usage_estimated"] is True
    assert row["cost_usd"] > 0


def test_client_leaving_stops_the_provider_and_settles_the_bill(world: World) -> None:
    world.primary.words = ["word "] * 200
    world.primary.chunk_delay = 0.02
    key = world.new_key(monthly_budget_usd=10)
    body = {"model": "smart", "messages": [{"role": "user", "content": "Hi"}], "stream": True}
    with (
        httpx.Client(base_url=world.url) as client,
        client.stream("POST", "/v1/chat/completions", json=body, headers=key) as response,
    ):
        lines = response.iter_lines()
        for _ in range(5):
            next(lines)
    wait_for(lambda: bool(world.ledger()))
    wait_for(lambda: world.primary.streams_cancelled == 1)
    row = world.ledger()[0]
    assert row["outcome"] == "client_disconnected"
    assert row["usage_estimated"] is True
    assert 0 < row["output_tokens"] < 200
    assert world.keys()[0]["reserved_usd"] == 0


# Budgets and limits


def test_spend_is_recorded_exactly(world: World) -> None:
    key = world.new_key(monthly_budget_usd=5)
    world.chat(key)
    # 10 tokens in at $1000 per million, 2 out at $2000 per million
    assert world.ledger()[0]["cost_usd"] == 0.014
    assert world.keys()[0]["spent_usd"] == 0.014
    assert world.keys()[0]["reserved_usd"] == 0
    today = world.admin("GET", "/usage").json()
    assert [(r["deployment"], r["requests"], r["cost_usd"]) for r in today] == [("primary", 1, 0.014)]


def test_budget_refuses_what_it_cannot_cover(world: World) -> None:
    response = world.chat(world.new_key(monthly_budget_usd=0.01))
    assert response.status_code == 402
    assert world.primary.calls == []


def test_budget_holds_under_parallel_requests(world: World) -> None:
    world.primary.delay = 0.1
    # The worst case of one request is a little over $0.20, so $0.50 covers two at a time.
    key = world.new_key(monthly_budget_usd=0.5)
    with ThreadPoolExecutor(12) as pool:
        statuses = [r.status_code for r in pool.map(lambda _: world.chat(key), range(12))]
    assert set(statuses) == {200, 402}
    assert world.keys()[0]["spent_usd"] <= 0.5
    assert world.keys()[0]["spent_usd"] == pytest.approx(0.014 * statuses.count(200))


def test_over_budget_requests_can_drop_to_a_free_model(world: World) -> None:
    response = world.chat(world.new_key(monthly_budget_usd=0.01), "thrifty")
    assert response.headers["x-gateway-deployment"] == "backup"
    assert world.primary.calls == []


def test_missing_usage_is_estimated_and_marked(world: World) -> None:
    world.primary.report_usage = False
    world.chat(world.new_key())
    row = world.ledger()[0]
    assert row["usage_estimated"] is True
    assert row["cost_usd"] > 0


@pytest.mark.parametrize("stream", [False, True])
def test_tool_calls_count_towards_an_estimated_bill(world: World, stream: bool) -> None:
    function = {"name": "search", "arguments": "x" * 594}
    message = {"role": "assistant", "content": None, "tool_calls": [{"index": 0, "function": function}]}
    world.primary.raw_reply = {"choices": [{"index": 0, "delta" if stream else "message": message}]}
    tools = [{"type": "function", "function": {"name": "search"}}]
    assert world.chat(world.new_key(), stream=stream, tools=tools).status_code == 200
    row = world.ledger()[0]
    assert (row["output_tokens"], row["usage_estimated"]) == (201, True)


def test_request_limit(world: World) -> None:
    key = world.new_key(requests_per_minute=2)
    responses = [world.chat(key) for _ in range(3)]
    assert [r.status_code for r in responses] == [200, 200, 429]
    assert 1 <= int(responses[2].headers["retry-after"]) <= 31


def test_token_limit_counts_what_was_really_used(world: World) -> None:
    # Each request reserves about 120 tokens but uses 12, so five fit in 200.
    key = world.new_key(tokens_per_minute=200)
    assert [world.chat(key, "primary-only").status_code for _ in range(5)] == [200] * 5


# Claude


def test_claude_is_translated_both_ways(world: World) -> None:
    response = world.chat(
        world.new_key(),
        "claude",
        messages=[{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
        max_tokens=50,
        temperature=0.3,
        stop="END",
        reasoning_effort="minimal",
        response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}},
    )
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "Hello there"
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"] == {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
    assert world.primary.headers[0]["authorization"] == "Bearer sk-claude"
    assert world.primary.calls[0] == {
        "model": "claude-opus-5-5",
        "max_tokens": 50,
        "system": "Be brief.",
        "messages": [{"role": "user", "content": "Hi"}],
        "stop_sequences": ["END"],
        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": {"type": "object"}}},
    }


def test_claude_streaming(world: World) -> None:
    world.primary.stop_reason = "max_tokens"
    events = read_stream(world, world.new_key(), "claude")
    assert text_of(events) == "Hello there"
    assert events[-2]["choices"][0]["finish_reason"] == "length"
    assert world.ledger()[0]["output_tokens"] == 2


def test_claude_refusal_is_reported(world: World) -> None:
    world.primary.stop_reason = "refusal"
    choice = world.chat(world.new_key(), "claude").json()["choices"][0]
    assert choice["finish_reason"] == "content_filter"


@pytest.mark.parametrize("status", [429, 500, 529])
def test_claude_failures_fail_over(world: World, status: int) -> None:
    world.primary.statuses = [status] * 2
    response = world.chat(world.new_key(), "claude-then-backup")
    assert response.headers["x-gateway-deployment"] == "backup"


def test_claude_stream_that_breaks_midway(world: World) -> None:
    world.primary.break_after = 1
    events = read_stream(world, world.new_key(), "claude-then-backup")
    assert text_of(events[:-1]) == "Hello"
    assert events[-1]["error"]["code"] == "broken_stream"


# Operations


@pytest.mark.parametrize("choices", [{"a": 1}, ["x"], [None], "abc", [{"message": "x"}], []])
def test_a_malformed_reply_fails_over_and_holds_no_budget(world: World, choices: object) -> None:
    world.primary.raw_reply = {"choices": choices}
    key = world.new_key(monthly_budget_usd=5)
    assert world.chat(key).headers["x-gateway-deployment"] == "backup"
    assert world.keys()[0]["reserved_usd"] == 0


@pytest.mark.parametrize("choices", [[None], "abc", [{"delta": "x"}], [{"delta": {"content": 1}}]])
def test_a_malformed_stream_fails_over(world: World, choices: object) -> None:
    world.primary.raw_reply = {"choices": choices}
    assert text_of(read_stream(world, world.new_key())) == "Backup here!"


@pytest.mark.parametrize(("depth", "accepted"), [(20, {200}), (180, {200, 400}), (400, {400})])
def test_deeply_nested_tools_never_crash_the_gateway(world: World, depth: int, accepted: set[int]) -> None:
    """Between the extremes, the limit depends on the operating system."""
    tool: dict[str, Any] = {}
    for _ in range(depth):
        tool = {"a": tool}
    assert world.chat(world.new_key(), tools=[tool]).status_code in accepted


def test_a_broken_database_is_reported(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    key = world.new_key()
    monkeypatch.setattr(world.app.state.gateway.store, "_read", raise_disk_full)
    for response in (world.client.get("/healthz"), world.chat(key)):
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "database_unavailable"
    monkeypatch.undo()
    assert world.client.get("/healthz").status_code == world.chat(key).status_code == 200


@pytest.mark.parametrize("options", [["--budget", "-3"], ["--rpm", "-5"], ["--route", "nope"]])
def test_the_command_line_checks_keys_too(
    options: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "gateway.yaml"
    config.write_text((Path(__file__).parent.parent / "gateway.example.yaml").read_text(encoding="utf-8"))
    command = ["llm-gateway", "--config", str(config), "create-key", "app"]
    monkeypatch.setattr("sys.argv", [*command, *options])
    with pytest.raises(SystemExit):
        main()
    monkeypatch.setattr("sys.argv", [*command, "--budget", "3"])
    main()
    assert capsys.readouterr().out.startswith("gw-")


def test_old_requests_are_deleted_at_startup(
    world: World, servers: Callable[[Any], Server], tmp_path: Path
) -> None:
    database = str(tmp_path / "old.db")
    store = Store(database, now=lambda: datetime(2020, 1, 1, tzinfo=UTC))
    key_id, _ = store.create_key("k")
    store.settle(None, RequestRecord("old", key_id, "smart", "d", 200, "ok", [], 1, 1, False, 5, 5))
    store.close()
    config = world.app.state.gateway.config.model_copy(
        update={"database": database, "keep_requests_days": 31}
    )
    app = create_app(config, ADMIN_KEY)
    servers(app)
    wait_for(lambda: app.state.gateway.store.recent_requests(10) == [])


def test_metrics_carry_no_key_names(world: World) -> None:
    world.chat(world.new_key(name="very-secret-customer"))
    text = world.client.get("/metrics").text
    assert "very-secret-customer" not in text
    families = {f.name: f for f in text_string_to_metric_families(text)}
    cost = next(s.value for s in families["gateway_cost_usd"].samples if s.name.endswith("_total"))
    assert cost == 0.014


def test_admin_input_is_checked(world: World) -> None:
    for body in (
        {},
        {"name": "  "},
        {"name": "x", "routes": ["nope"]},
        {"name": "x", "monthly_budget_usd": -1},
        {"name": "x", "requests_per_minute": 10**30},
    ):
        response = world.admin("POST", "/keys", json=body)
        assert response.status_code == 400
        assert "error" in response.json()


def test_guessing_the_admin_key_is_stopped(world: World) -> None:
    def guess(key: str) -> int:
        return world.client.get("/admin/keys", headers={"authorization": f"Bearer {key}"}).status_code

    client_key = world.new_key()
    assert [guess(f"guess-{n}") for n in range(12)] == [401] * 10 + [429] * 2
    assert world.admin("GET", "/keys").status_code == 429
    assert world.chat(client_key).status_code == 200


def test_dashboard_is_served_with_its_assets(world: World) -> None:
    page = world.client.get("/", follow_redirects=True)
    assert page.status_code == 200
    assert "default-src 'none'" in page.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
    assert page.headers["cache-control"] == "no-cache"
    for kind in ("js", "css"):
        assert world.client.get(f"/dashboard.{kind}").status_code == 200
    assert world.client.get("/dashboard.py").status_code == 404


# Talking to providers


def test_a_long_streamed_line_gets_through(world: World) -> None:
    world.primary.words = ["x" * 200_000]
    assert len(text_of(read_stream(world, world.new_key()))) == 200_000


def test_redirects_are_not_followed(world: World) -> None:
    world.primary.statuses = [307, 307]
    world.primary.location = world.backup_url + "/v1/chat/completions"
    response = world.chat(world.new_key())
    assert response.headers["x-gateway-deployment"] == "backup"
    assert "primary:http_307" in outcomes(world)
    assert all("authorization" not in headers for headers in world.backup.headers)


# Reusing answers


def test_a_repeat_is_answered_from_memory(world: World) -> None:
    key = world.new_key()
    first, second = world.chat(key, "reusing"), world.chat(key, "reusing")
    assert second.status_code == 200
    assert second.json() == first.json()
    assert "x-gateway-reused" not in first.headers
    assert second.headers["x-gateway-reused"] == "true"
    assert len(world.primary.calls) == 1
    repeat, original = world.ledger()
    assert (repeat["outcome"], repeat["status"], repeat["cost_usd"]) == ("reused", 200, 0)
    assert original["cost_usd"] > 0
    assert world.keys()[0]["saved_usd"] == original["cost_usd"]
    assert world.keys()[0]["spent_usd"] == original["cost_usd"]


def test_reuse_is_off_by_default(world: World) -> None:
    key = world.new_key()
    world.chat(key), world.chat(key)
    assert len(world.primary.calls) == 2


def test_keys_do_not_share_answers(world: World) -> None:
    world.chat(world.new_key(), "reusing")
    assert "x-gateway-reused" not in world.chat(world.new_key(), "reusing").headers
    assert len(world.primary.calls) == 2


def test_streams_and_tools_are_not_reused(world: World) -> None:
    key = world.new_key()
    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    for _ in range(2):
        read_stream(world, key, "reusing")
        world.chat(key, "reusing", tools=tools)
    assert len(world.primary.calls) == 4


def test_cut_off_answers_are_not_reused(world: World) -> None:
    message = {"role": "assistant", "content": "Hel"}
    world.primary.raw_reply = {"choices": [{"index": 0, "message": message, "finish_reason": "length"}]}
    key = world.new_key()
    world.chat(key, "reusing"), world.chat(key, "reusing")
    assert len(world.primary.calls) == 2


def test_a_fallback_answer_is_not_reused(world: World) -> None:
    key = world.new_key()
    world.primary.statuses = [401]
    assert world.chat(key, "reusing").headers["x-gateway-deployment"] == "backup"
    assert world.chat(key, "reusing").headers["x-gateway-deployment"] == "primary"


def test_a_repeat_works_when_the_budget_is_gone(world: World) -> None:
    key = world.new_key(monthly_budget_usd=0.25)
    assert world.chat(key, "reusing").status_code == 200
    while world.chat(key, "primary-only").status_code == 200:
        pass
    assert world.chat(key, "reusing", temperature=0.5).status_code == 402
    assert world.chat(key, "reusing").headers["x-gateway-reused"] == "true"


def test_a_repeat_counts_towards_the_request_limit(world: World) -> None:
    key = world.new_key(requests_per_minute=2)
    assert [world.chat(key, "reusing").status_code for _ in range(3)] == [200, 200, 429]


def test_a_repeat_uses_none_of_the_token_limit(world: World) -> None:
    world.primary.words = ["word "] * 300
    key = world.new_key(tokens_per_minute=1200)  # the answer leaves too little for another like it
    assert world.chat(key, "reusing").status_code == 200
    assert world.chat(key, "reusing", temperature=0.5).status_code == 429
    assert world.chat(key, "reusing").headers["x-gateway-reused"] == "true"


def test_a_revoked_key_gets_nothing_from_memory(world: World) -> None:
    key = world.new_key()
    world.chat(key, "reusing")
    world.admin("DELETE", f"/keys/{world.keys()[0]['id']}")
    assert world.chat(key, "reusing").status_code == 401


def test_an_older_version_can_still_write(tmp_path: Path) -> None:
    """Going back to the previous release has to work on a database this one has used."""
    path = str(tmp_path / "gateway.db")
    store = Store(path)
    key_id, _ = store.create_key("old")
    store.close()
    with sqlite3.connect(path) as db:
        values = ("r1", key_id, "2026-12-20", "smart", None, 200, "ok", "[]", 1, 1, 0, 0, 1)
        db.execute("INSERT INTO requests VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", values)
    db.close()


def test_savings_leave_out_what_the_budget_would_have_refused(world: World) -> None:
    key = world.new_key(monthly_budget_usd=0.22)  # enough for one request: 0.21 is reserved, 0.014 spent
    world.chat(key, "primary-only", temperature=0.1)
    assert world.chat(key, "primary-only").status_code == 402
    key = world.new_key(monthly_budget_usd=0.22)
    world.chat(key, "reusing")
    assert world.chat(key, "reusing").headers["x-gateway-reused"] == "true"
    assert world.keys()[1]["saved_usd"] == 0
