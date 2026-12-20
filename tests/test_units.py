"""Rules that are easiest to pin down without any HTTP: limits, breaker, money, config."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from llm_gateway.breaker import CircuitBreaker
from llm_gateway.config import Deployment, GatewayConfig, Route, load_config
from llm_gateway.errors import GatewayError
from llm_gateway.limits import Lockout, RateLimiter
from llm_gateway.providers.base import parse_retry_after
from llm_gateway.reuse import ENTRY_BYTES, Answer, AnswerCache, fingerprint
from llm_gateway.schemas import ChatRequest
from llm_gateway.store import ApiKey, RequestRecord, Store


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


# Rate limits


def test_requests_refill_steadily() -> None:
    clock = Clock()
    limiter = RateLimiter(clock)
    limiter.acquire("k", rpm=2, tpm=None, tokens=0)
    limiter.acquire("k", rpm=2, tpm=None, tokens=0)
    with pytest.raises(GatewayError) as error:
        limiter.acquire("k", rpm=2, tpm=None, tokens=0)
    assert error.value.status == 429
    assert error.value.retry_after == pytest.approx(30)
    clock.now += 30
    limiter.acquire("k", rpm=2, tpm=None, tokens=0)


def test_a_refused_request_takes_nothing() -> None:
    limiter = RateLimiter(Clock())
    limiter.acquire("k", rpm=2, tpm=100, tokens=90)
    with pytest.raises(GatewayError):
        limiter.acquire("k", rpm=2, tpm=100, tokens=50)  # too many tokens, so the request isn't spent
    limiter.acquire("k", rpm=2, tpm=100, tokens=10)


def test_unused_tokens_come_back() -> None:
    limiter = RateLimiter(Clock())
    limiter.acquire("k", rpm=None, tpm=100, tokens=100)
    limiter.adjust_tokens("k", 60)
    limiter.acquire("k", rpm=None, tpm=100, tokens=60)


def test_a_request_that_can_never_fit_is_a_400_not_a_429() -> None:
    with pytest.raises(GatewayError) as error:
        RateLimiter(Clock()).acquire("k", rpm=None, tpm=100, tokens=101)
    assert error.value.status == 400


def test_keys_do_not_share_limits() -> None:
    limiter = RateLimiter(Clock())
    limiter.acquire("a", rpm=1, tpm=None, tokens=0)
    limiter.acquire("b", rpm=1, tpm=None, tokens=0)


# Circuit breaker


def test_wrong_admin_keys_lock_out_one_address_for_a_while() -> None:
    now = [0.0]
    lockout = Lockout(limit=3, seconds=60, clock=lambda: now[0])
    for _ in range(3):
        lockout.check("a")
        lockout.failed("a")
        now[0] += 10
    with pytest.raises(GatewayError) as error:
        lockout.check("a")
    assert (error.value.status, error.value.retry_after) == (429, 30)
    lockout.check("b")
    now[0] = 61
    lockout.check("a")


def test_breaker_opens_then_lets_one_trial_through() -> None:
    clock = Clock()
    breaker = CircuitBreaker(threshold=2, cooldown_s=10, clock=clock)
    for _ in range(2):
        assert breaker.allow()
        breaker.failed()
    assert breaker.state == "open"
    assert not breaker.allow()
    clock.now += 10
    assert breaker.state == "half_open"
    assert breaker.allow()
    assert not breaker.allow()  # only one trial at a time
    breaker.succeeded()
    assert breaker.state == "closed"


def test_failed_trial_reopens_at_once() -> None:
    clock = Clock()
    breaker = CircuitBreaker(threshold=5, cooldown_s=10, clock=clock)
    for _ in range(5):
        breaker.failed()
    clock.now += 10
    assert breaker.allow()
    breaker.failed()
    assert breaker.state == "open"


def test_abandoned_trial_does_not_block_the_next() -> None:
    clock = Clock()
    breaker = CircuitBreaker(threshold=1, cooldown_s=10, clock=clock)
    breaker.failed()
    clock.now += 10
    assert breaker.allow()
    breaker.abandoned()
    assert breaker.allow()


def test_success_resets_the_failure_count() -> None:
    breaker = CircuitBreaker(threshold=2, cooldown_s=10, clock=Clock())
    breaker.failed()
    breaker.succeeded()
    breaker.failed()
    assert breaker.state == "closed"


def test_rate_limit_pauses_for_as_long_as_the_provider_asked() -> None:
    clock = Clock()
    breaker = CircuitBreaker(threshold=5, cooldown_s=10, clock=clock)
    breaker.rate_limited(retry_after=60)
    clock.now += 59
    assert not breaker.allow()
    clock.now += 1
    assert breaker.allow()


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("5", 5.0),
        ("0.5", 0.5),
        (None, None),
        ("Wed, 21 Oct 2026 07:28:00 GMT", None),
        ("-1", None),
        ("99999", 3600.0),
    ],
)
def test_retry_after(header: str | None, expected: float | None) -> None:
    assert parse_retry_after(header) == expected


# Money


def deployment(**changes: Any) -> Deployment:
    base = {
        "provider": "openai",
        "base_url": "http://x/",
        "model": "m",
        "input_usd_per_mtok": "0.10",
        "output_usd_per_mtok": "0.50",
    }
    return Deployment.model_validate(base | changes)


def test_cost_is_exact_and_rounds_up() -> None:
    assert deployment().cost_nano(1_000_000, 1_000_000) == 600_000_000  # $0.60
    assert deployment().cost_nano(1, 0) == 100
    assert deployment(input_usd_per_mtok="0.0375").cost_nano(1, 0) == 38  # 37.5 rounds up


def make_key(store: Store, budget: int | None) -> ApiKey:
    key = store.find_key(store.create_key("k", budget_nano=budget)[1])
    assert key is not None
    return key


def record(key: ApiKey, cost: int, request_id: str = "r1") -> RequestRecord:
    return RequestRecord(request_id, key.id, "smart", "d", 200, "ok", [], 1, 1, False, cost, 5)


def test_parallel_reservations_cannot_overspend(tmp_path: Path) -> None:
    store = Store(str(tmp_path / "g.db"))
    key = make_key(store, budget=1000)

    def reserve(_: int) -> bool:
        try:
            store.reserve(key, 100)
        except GatewayError:
            return False
        return True

    with ThreadPoolExecutor(16) as pool:
        assert sum(pool.map(reserve, range(50))) == 10
    assert store.remaining_nano(key) == 0


def test_settling_swaps_the_reservation_for_the_real_cost(tmp_path: Path) -> None:
    store = Store(str(tmp_path / "g.db"))
    key = make_key(store, budget=1000)
    store.settle(store.reserve(key, 900), record(key, 50))
    assert store.remaining_nano(key) == 950


def test_free_models_still_work_when_the_budget_is_gone(tmp_path: Path) -> None:
    store = Store(str(tmp_path / "g.db"))
    key = make_key(store, budget=100)
    store.settle(store.reserve(key, 100), record(key, 120))  # real cost came in above the estimate
    with pytest.raises(GatewayError):
        store.reserve(key, 1)
    store.reserve(key, 0)


def test_budget_starts_again_each_month(tmp_path: Path) -> None:
    now = [datetime(2026, 1, 31, 23, 59, tzinfo=UTC)]
    store = Store(str(tmp_path / "g.db"), now=lambda: now[0])
    key = make_key(store, budget=100)
    january = store.reserve(key, 100)
    now[0] = datetime(2026, 2, 1, tzinfo=UTC)
    assert store.remaining_nano(key) == 100
    store.settle(january, record(key, 80))  # finished in February, billed to January
    assert store.remaining_nano(key) == 100


def test_restart_clears_reservations_but_not_spend(tmp_path: Path) -> None:
    path = str(tmp_path / "g.db")
    store = Store(path)
    key = make_key(store, budget=1000)
    store.settle(store.reserve(key, 100), record(key, 100))
    store.reserve(key, 500)  # the process dies before settling this one
    store.close()
    store = Store(path)
    store.take_over()
    assert store.remaining_nano(key) == 900


def test_a_second_gateway_cannot_take_the_database(tmp_path: Path) -> None:
    path = str(tmp_path / "g.db")
    running, second = Store(path), Store(path)
    running.take_over()
    key = make_key(running, budget=1000)
    running.reserve(key, 500)
    with pytest.raises(RuntimeError, match="already using"):
        second.take_over()
    assert running.remaining_nano(key) == 500
    second.close()
    running.close()
    after = Store(path)
    after.take_over()
    assert after.remaining_nano(key) == 1000


def test_forgetting_old_requests_leaves_budgets_alone(tmp_path: Path) -> None:
    now = [datetime(2026, 3, 1, tzinfo=UTC)]
    store = Store(str(tmp_path / "g.db"), now=lambda: now[0])
    key = make_key(store, budget=1000)
    store.settle(store.reserve(key, 100), record(key, 100, "old"))
    now[0] = datetime(2026, 3, 31, tzinfo=UTC)
    store.settle(store.reserve(key, 100), record(key, 100, "new"))
    assert store.forget_requests(31) == 0
    now[0] = datetime(2026, 4, 2, tzinfo=UTC)
    assert store.forget_requests(31) == 1
    assert [r["id"] for r in store.recent_requests(10)] == ["new"]
    now[0] = datetime(2026, 3, 31, tzinfo=UTC)
    assert store.remaining_nano(key) == 800


def test_key_secrets_are_not_stored(tmp_path: Path) -> None:
    path = tmp_path / "g.db"
    store = Store(str(path))
    _, secret = store.create_key("k")
    store.close()
    stored = b"".join(p.read_bytes() for p in tmp_path.iterdir())
    assert secret.encode() not in stored


# Configuration and requests


def test_example_config_loads_and_is_free() -> None:
    config = load_config(Path(__file__).parent.parent / "gateway.example.yaml")
    assert all(d.input_usd_per_mtok == d.output_usd_per_mtok == 0 for d in config.deployments.values())


@pytest.mark.parametrize(
    "changes",
    [
        {"base_url": None},
        {"provider": "anthropic", "api_key_env": None},
        {"provider": "anthropic", "api_key_env": "K", "supports": ["tools"]},
        {"default_max_tokens": 10, "max_tokens_limit": 5},
        {"input_usd_per_mtok": -1},
        {"unknown_setting": 1},
    ],
)
def test_bad_deployments_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        deployment(**changes)


def test_routes_must_point_at_real_deployments() -> None:
    with pytest.raises(ValidationError, match="unknown deployments"):
        GatewayConfig.model_validate(
            {"deployments": {"a": deployment().model_dump()}, "routes": {"r": {"deployments": ["b"]}}}
        )


def test_input_estimate_is_above_a_typical_count() -> None:
    text = "The quick brown fox jumps over the lazy dog. " * 100  # 10 tokens a sentence
    request = ChatRequest.model_validate({"model": "m", "messages": [{"role": "user", "content": text}]})
    assert 1000 < request.estimated_input_tokens() < 2000


# Reusing answers


def ask(text: str = "Hi", **options: Any) -> ChatRequest:
    return ChatRequest.model_validate(
        {"model": "smart", "messages": [{"role": "user", "content": text}], **options}
    )


def answer(size: int = 1) -> Answer:
    return Answer("primary", b"x" * size, 5)


def test_only_the_same_request_from_the_same_key_matches() -> None:
    first = fingerprint("key_a", ask())
    assert fingerprint("key_a", ask()) == first
    others = [
        fingerprint("key_b", ask()),
        fingerprint("key_a", ask("Hello")),
        fingerprint("key_a", ask(temperature=0.5)),
        fingerprint("key_a", ask(max_tokens=5)),
        fingerprint("key_a", ask(model="other")),
    ]
    assert len({first, *others}) == 6


def test_answers_are_forgotten_on_time() -> None:
    clock = Clock()
    cache = AnswerCache(clock=clock)
    cache.put("a", answer(), seconds=60)
    clock.now += 59
    assert cache.get("a") == answer()
    clock.now += 1
    assert cache.get("a") is None


def test_the_least_recently_used_answer_makes_room() -> None:
    cache = AnswerCache(max_bytes=25 + 2 * ENTRY_BYTES)
    cache.put("a", answer(10), 60)
    cache.put("b", answer(10), 60)
    cache.get("a")
    cache.put("c", answer(10), 60)
    assert cache.get("a") and cache.get("c")
    assert cache.get("b") is None


def test_replacing_an_answer_frees_the_old_one() -> None:
    cache = AnswerCache(max_bytes=25 + 2 * ENTRY_BYTES)
    for _ in range(5):
        cache.put("a", answer(10), 60)
    cache.put("b", answer(10), 60)
    assert cache.get("a") and cache.get("b")


def test_an_answer_that_cannot_fit_is_not_kept() -> None:
    cache = AnswerCache(max_bytes=25 + 2 * ENTRY_BYTES)
    cache.put("small", answer(10), 60)
    cache.put("big", answer(26 + 2 * ENTRY_BYTES), 60)
    assert cache.get("big") is None
    assert cache.get("small")


@pytest.mark.parametrize("seconds", [0, 86_401])
def test_reuse_time_has_limits(seconds: int) -> None:
    with pytest.raises(ValidationError):
        Route(deployments=["a"], reuse_answers_for_s=seconds)


def test_expired_answers_can_be_cleared_without_being_asked_for() -> None:
    clock = Clock()
    cache = AnswerCache(clock=clock)
    cache.put("a", answer(), seconds=60)
    cache.put("b", answer(), seconds=120)
    clock.now += 60
    cache.drop_expired()
    assert len(cache) == 1
    assert cache.get("b")


def test_small_answers_count_for_the_memory_they_really_take() -> None:
    cache = AnswerCache(max_bytes=10 * ENTRY_BYTES)
    for number in range(100):
        cache.put(str(number), answer(1), 60)
    assert len(cache) == 9
