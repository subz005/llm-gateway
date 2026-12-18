"""Errors the gateway raises, and how they look to a client."""

from __future__ import annotations

from typing import Any


class GatewayError(Exception):
    """An error that is returned to the client in OpenAI's error format."""

    def __init__(self, status: int, code: str, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.retry_after = retry_after

    def body(self) -> dict[str, Any]:
        kind = "invalid_request_error" if self.status < 429 else "gateway_error"
        return {"error": {"message": self.message, "type": kind, "code": self.code}}


class ProviderError(Exception):
    """A failed call to one provider.

    ``status`` is None when no HTTP response arrived (timeout, refused connection, broken stream).
    """

    def __init__(self, message: str, status: int | None = None, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.retry_after = retry_after

    @property
    def is_request_fault(self) -> bool:
        """True when the request itself is bad, so another provider would reject it too."""
        return self.status in (400, 413, 422)

    @property
    def is_rate_limit(self) -> bool:
        return self.status == 429

    @property
    def is_transient(self) -> bool:
        """True when the same deployment might succeed if asked again straight away."""
        return self.status is None or self.status in (408, 500, 502, 503, 504, 529)
