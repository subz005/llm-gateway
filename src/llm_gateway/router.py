"""Tries a route's deployments in order until one answers."""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from .breaker import CircuitBreaker
from .config import Deployment, GatewayConfig
from .errors import GatewayError, ProviderError
from .metrics import Metrics
from .providers import Provider
from .providers.base import Json
from .schemas import ChatRequest

log = logging.getLogger(__name__)


@dataclass
class Trace:
    """What happened while a request was being routed. Saved in the ledger."""

    attempts: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class OpenStream:
    """A stream that has already produced its first piece of content."""

    deployment: str
    buffered: list[Json]
    rest: AsyncGenerator[Json]
    on_break: Callable[[], None]

    async def chunks(self) -> AsyncGenerator[Json]:
        for chunk in self.buffered:
            yield chunk
        try:
            async for chunk in self.rest:
                yield chunk
        except ProviderError:
            self.on_break()
            raise

    async def aclose(self) -> None:
        await self.rest.aclose()


class Router:
    def __init__(
        self,
        config: GatewayConfig,
        providers: dict[str, Provider],
        metrics: Metrics,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._config = config
        self._providers = providers
        self._metrics = metrics
        self._sleep = sleep
        self.breakers = {
            name: CircuitBreaker(config.breaker.failure_threshold, config.breaker.cooldown_s)
            for name in config.deployments
        }

    def candidates(self, request: ChatRequest) -> list[str]:
        """The route's deployments that are able to serve this request, in order."""
        needs = request.needs()
        names = self._config.routes[request.model].deployments
        able = [name for name in names if needs <= self._config.deployments[name].supports]
        if not able:
            raise GatewayError(
                400,
                "unsupported_feature",
                f"No deployment behind '{request.model}' supports {', '.join(sorted(needs))}.",
            )
        return able

    def max_tokens(self, name: str, request: ChatRequest) -> int:
        deployment = self._config.deployments[name]
        return min(request.requested_max_tokens or deployment.default_max_tokens, deployment.max_tokens_limit)

    def _count(self, trace: Trace, name: str, outcome: str) -> None:
        trace.attempts.append({"deployment": name, "outcome": outcome})
        self._metrics.attempts.labels(name, outcome).inc()

    async def complete(self, request: ChatRequest, names: list[str], trace: Trace) -> tuple[str, Json]:
        async def call(name: str, deployment: Deployment) -> Json:
            try:
                async with asyncio.timeout(deployment.timeout_s):
                    return await self._providers[name].complete(request, self.max_tokens(name, request))
            except TimeoutError as error:
                raise ProviderError(f"no answer within {deployment.timeout_s:g}s") from error

        return await self._first_success(names, call, trace)

    async def open_stream(self, request: ChatRequest, names: list[str], trace: Trace) -> OpenStream:
        """Connect and wait for the first content.

        Nothing has been sent to the client at that point, so failing over is still invisible to it.
        """

        async def call(name: str, deployment: Deployment) -> OpenStream:
            def on_break() -> None:
                self.breakers[name].failed()
                self._count(trace, name, "broken_stream")

            chunks = self._providers[name].stream(request, self.max_tokens(name, request))
            stream = OpenStream(name, [], chunks, on_break)
            try:
                async with asyncio.timeout(deployment.first_token_timeout_s):
                    async for chunk in chunks:
                        stream.buffered.append(chunk)
                        if _has_content(chunk):
                            break
            except TimeoutError as error:
                await chunks.aclose()
                raise ProviderError(f"no output within {deployment.first_token_timeout_s:g}s") from error
            except BaseException:
                await chunks.aclose()
                raise
            return stream

        _, stream = await self._first_success(names, call, trace)
        return stream

    async def _first_success[T](
        self, names: list[str], call: Callable[[str, Deployment], Awaitable[T]], trace: Trace
    ) -> tuple[str, T]:
        last: ProviderError | None = None
        only_rate_limits = True
        for name in names:
            breaker = self.breakers[name]
            for attempt in range(self._config.retries_per_deployment + 1):
                if not breaker.allow():
                    if attempt == 0:
                        self._count(trace, name, "skipped_unhealthy")
                        only_rate_limits = False
                    break
                try:
                    result = await call(name, self._config.deployments[name])
                except ProviderError as error:
                    if error.is_request_fault:
                        breaker.succeeded()  # it is up and answering; the request was the problem
                        self._count(trace, name, "rejected_request")
                        raise GatewayError(error.status or 400, "provider_rejected", error.message) from error
                    last = error
                    log.warning("deployment %s failed: %s", name, error.message)
                    if error.is_rate_limit:
                        breaker.rate_limited(error.retry_after)
                        self._count(trace, name, "rate_limited")
                        break
                    only_rate_limits = False
                    breaker.failed()
                    self._count(trace, name, f"http_{error.status}" if error.status else "unreachable")
                    if not error.is_transient:
                        break
                    if attempt < self._config.retries_per_deployment:
                        await self._sleep(random.uniform(0.05, 0.2) * 2**attempt)
                except BaseException:
                    breaker.abandoned()
                    raise
                else:
                    breaker.succeeded()
                    self._count(trace, name, "ok")
                    return name, result
        if last is not None and only_rate_limits:
            raise GatewayError(
                429, "providers_rate_limited", "Every provider is rate limited.", last.retry_after or 5
            )
        raise GatewayError(503, "no_provider_available", "No provider could answer. Try again shortly.", 5)


def _has_content(chunk: Json) -> bool:
    for choice in chunk.get("choices") or []:
        delta = choice.get("delta") or {}
        if any(delta.get(field) for field in ("content", "tool_calls", "reasoning_content")):
            return True
        if choice.get("finish_reason"):
            return True
    return False
