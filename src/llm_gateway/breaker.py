"""A circuit breaker per deployment, so a provider that is down stops costing every request a timeout."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Literal

State = Literal["closed", "open", "half_open"]


class CircuitBreaker:
    """Closed until ``threshold`` failures in a row, then open for ``cooldown_s``.

    After the cooldown a single trial request is let through: success closes the breaker, failure
    opens it again. Every ``allow()`` that returns True must be followed by exactly one of
    ``succeeded``, ``failed``, ``rate_limited`` or ``abandoned``.
    """

    def __init__(
        self, threshold: int, cooldown_s: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._threshold = threshold
        self._cooldown_s = cooldown_s
        self._clock = clock
        self._failures = 0
        self._open_until: float | None = None
        self._trial_running = False

    @property
    def state(self) -> State:
        if self._open_until is None:
            return "closed"
        return "open" if self._clock() < self._open_until else "half_open"

    def allow(self) -> bool:
        state = self.state
        if state == "closed":
            return True
        if state == "open" or self._trial_running:
            return False
        self._trial_running = True
        return True

    def succeeded(self) -> None:
        self._failures = 0
        self._open_until = None
        self._trial_running = False

    def failed(self) -> None:
        self._failures += 1
        if self._trial_running or self._failures >= self._threshold:
            self._open(self._cooldown_s)
        self._trial_running = False

    def rate_limited(self, retry_after: float | None) -> None:
        """A 429 is the provider asking for a pause, so one is enough to stop sending."""
        self._open(retry_after if retry_after is not None else min(5.0, self._cooldown_s))
        self._trial_running = False

    def abandoned(self) -> None:
        """The attempt ended without saying anything about the provider's health."""
        self._trial_running = False

    def _open(self, seconds: float) -> None:
        self._open_until = max(self._open_until or 0.0, self._clock() + seconds)
