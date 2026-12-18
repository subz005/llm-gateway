"""What the router expects of a provider."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any, Protocol

from ..schemas import ChatRequest

Json = dict[str, Any]


class Provider(Protocol):
    """Both methods speak OpenAI's response format and raise ``ProviderError`` on any failure."""

    async def complete(self, request: ChatRequest, max_tokens: int) -> Json: ...

    def stream(self, request: ChatRequest, max_tokens: int) -> AsyncGenerator[Json]:
        """Yield chunks. The last one carries ``usage`` if the provider reported it."""
        ...

    async def aclose(self) -> None: ...


def parse_retry_after(value: str | None) -> float | None:
    """Only the seconds form is used; the HTTP-date form is rare here and treated as absent."""
    try:
        seconds = float(value) if value is not None else None
    except ValueError:
        return None
    return min(seconds, 3600.0) if seconds is not None and seconds >= 0 else None
