"""Answers kept in memory for a while, so that an identical request is not paid for twice."""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from .schemas import ChatRequest

ENTRY_BYTES = 400  # roughly what an entry takes besides the answer itself


@dataclass(frozen=True)
class Answer:
    deployment: str
    body: bytes
    cost_nano: int

    @property
    def size(self) -> int:
        return len(self.body) + ENTRY_BYTES


def fingerprint(key_id: str, request: ChatRequest) -> str:
    """The same for two requests only if the key, the messages and every setting are the same."""
    return hashlib.sha256(f"{key_id}\n{request.model_dump_json()}".encode()).hexdigest()


class AnswerCache:
    """Drops what was used longest ago once the answers together pass ``max_bytes``."""

    def __init__(
        self, max_bytes: int = 64 * 1024 * 1024, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._max_bytes = max_bytes
        self._clock = clock
        self._size = 0
        self._answers: OrderedDict[str, tuple[float, Answer]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._answers)

    def get(self, fingerprint: str) -> Answer | None:
        found = self._answers.get(fingerprint)
        if found is None:
            return None
        expires, answer = found
        if self._clock() >= expires:
            self._remove(fingerprint)
            return None
        self._answers.move_to_end(fingerprint)
        return answer

    def put(self, fingerprint: str, answer: Answer, seconds: float) -> None:
        if answer.size > self._max_bytes:
            return
        if fingerprint in self._answers:
            self._remove(fingerprint)
        self._answers[fingerprint] = (self._clock() + seconds, answer)
        self._size += answer.size
        while self._size > self._max_bytes:
            self._remove(next(iter(self._answers)))

    def drop_expired(self) -> None:
        now = self._clock()
        for fingerprint in [f for f, (expires, _) in self._answers.items() if now >= expires]:
            self._remove(fingerprint)

    def _remove(self, fingerprint: str) -> None:
        _, answer = self._answers.pop(fingerprint)
        self._size -= answer.size
