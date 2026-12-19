"""Per-key requests-per-minute and tokens-per-minute limits, as token buckets held in memory."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from .errors import GatewayError


@dataclass
class _Bucket:
    capacity: float
    level: float
    updated: float

    def refill(self, now: float) -> None:
        self.level = min(self.capacity, self.level + (now - self.updated) * self.capacity / 60)
        self.updated = now

    def wait_for(self, amount: float) -> float:
        """Seconds until ``amount`` is available."""
        return max(0.0, (amount - self.level) * 60 / self.capacity)


class RateLimiter:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._buckets: dict[tuple[str, str], _Bucket] = {}

    def _bucket(self, key_id: str, kind: str, capacity: int) -> _Bucket:
        now = self._clock()
        bucket = self._buckets.get((key_id, kind))
        if bucket is None or bucket.capacity != capacity:
            bucket = self._buckets[key_id, kind] = _Bucket(capacity, capacity, now)
        bucket.refill(now)
        return bucket

    def acquire(self, key_id: str, rpm: int | None, tpm: int | None, tokens: int) -> None:
        """Take one request and ``tokens`` tokens, or raise without taking either."""
        wanted: list[tuple[_Bucket, float, str]] = []
        if rpm is not None:
            wanted.append((self._bucket(key_id, "requests", rpm), 1, "requests"))
        if tpm is not None:
            if tokens > tpm:
                raise GatewayError(
                    400,
                    "request_too_large",
                    f"This request may use {tokens} tokens, above the key's limit of {tpm} per minute. "
                    "Shorten it or lower max_tokens.",
                )
            wanted.append((self._bucket(key_id, "tokens", tpm), tokens, "tokens"))
        for bucket, amount, kind in wanted:
            wait = bucket.wait_for(amount)
            if wait > 0:
                raise GatewayError(
                    429, "rate_limit_exceeded", f"This key's {kind} per minute limit is used up.", wait
                )
        for bucket, amount, _ in wanted:
            bucket.level -= amount

    def adjust_tokens(self, key_id: str, unused: int) -> None:
        """Return tokens that were reserved but not used (or take more, if ``unused`` is negative)."""
        bucket = self._buckets.get((key_id, "tokens"))
        if bucket:
            bucket.level = min(bucket.capacity, bucket.level + unused)


class Lockout:
    """Turns an address away for a while after too many wrong admin keys, even if the next one is right."""

    def __init__(
        self, limit: int = 10, seconds: float = 60, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._limit = limit
        self._seconds = seconds
        self._clock = clock
        self._failures: dict[str, list[float]] = {}

    def check(self, address: str) -> None:
        start = self._clock() - self._seconds
        recent = [at for at in self._failures.get(address, []) if at > start]
        if len(recent) >= self._limit:
            raise GatewayError(
                429, "too_many_attempts", "Too many wrong admin keys. Try again later.", recent[0] - start
            )

    def failed(self, address: str) -> None:
        now = self._clock()
        current = {a: times for a, times in self._failures.items() if times[-1] > now - self._seconds}
        current[address] = [*current.get(address, []), now][-self._limit :]
        self._failures = current
