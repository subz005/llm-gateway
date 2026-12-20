"""The HTTP layer: authentication, limits, accounting and the admin API."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import sqlite3
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.requests import ClientDisconnect
from starlette.types import Receive, Scope, Send

from .config import GatewayConfig
from .errors import GatewayError, ProviderError
from .limits import Lockout, RateLimiter
from .metrics import Metrics
from .providers import Provider, build_provider
from .reuse import Answer, AnswerCache, fingerprint
from .router import OpenStream, Router, Trace
from .schemas import ChatRequest
from .store import ApiKey, RequestRecord, Reservation, Store

NANO = 1_000_000_000
MAX_BODY_BYTES = 4 * 1024 * 1024
MIN_ADMIN_KEY_LENGTH = 16
_STATIC = Path(__file__).parent / "static"
_PAGE_HEADERS = {
    "content-security-policy": "default-src 'none'; style-src 'self'; script-src 'self'; connect-src 'self'; "
    "base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
    "x-content-type-options": "nosniff",
    "cache-control": "no-cache",  # otherwise browsers keep running the old page after an upgrade
}

log = logging.getLogger(__name__)


class Gateway:
    """Everything one running gateway shares between requests."""

    def __init__(
        self,
        config: GatewayConfig,
        store: Store,
        providers: dict[str, Provider],
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.config = config
        self.store = store
        self.providers = providers
        self.limiter = RateLimiter()
        self.metrics = Metrics()
        self.answers = AnswerCache()
        self.router = Router(config, providers, self.metrics, sleep)


class Call:
    """One client request from admission to ledger row. ``finish`` takes effect once."""

    def __init__(self, gateway: Gateway, key: ApiKey, request: ChatRequest) -> None:
        self.id = "req_" + uuid.uuid4().hex
        self.request = request
        self.trace = Trace()
        self._gateway = gateway
        self._key = key
        self._started = time.perf_counter()
        self._input_estimate = request.estimated_input_tokens()
        self._held_tokens = 0
        self._reservation: Reservation | None = None
        self._finished = False
        self._cost_nano = 0

    @property
    def _reuse_seconds(self) -> int | None:
        """How long this request's answer may be reused, or None when it may not be."""
        if self.request.stream or "tools" in self.request.needs():
            return None
        return self._gateway.config.routes[self.request.model].reuse_answers_for_s

    def reuse(self) -> Answer | None:
        """An earlier answer to this very request. It costs nothing, so only the request limit applies."""
        if self._reuse_seconds is None:
            return None
        answer = self._gateway.answers.get(fingerprint(self._key.id, self.request))
        if answer:
            self._gateway.limiter.acquire(self._key.id, self._key.rpm, None, 0)
        return answer

    def keep(self, deployment: str, body: dict[str, Any], content: bytes) -> None:
        """Remember the answer, if it is complete and came from the deployment the route prefers."""
        preferred = self._gateway.router.candidates(self.request)[0]
        complete = body["choices"][0].get("finish_reason") == "stop"
        if self._reuse_seconds and complete and deployment == preferred:
            answer = Answer(deployment, content, self._cost_nano)
            self._gateway.answers.put(fingerprint(self._key.id, self.request), answer, self._reuse_seconds)

    def admit(self) -> list[str]:
        """Check limits and budget, reserve the worst case, and return the deployments to try."""
        router = self._gateway.router
        names = router.candidates(self.request)
        costs = {name: self.worst_cost(name) for name in names}

        remaining = self._gateway.store.remaining_nano(self._key)
        route = self._gateway.config.routes[self.request.model]
        if remaining is not None and route.downgrade_when_over_budget:
            affordable = [name for name in names if costs[name] == 0 or costs[name] <= remaining]
            names = affordable or names

        tokens = self._input_estimate + max(router.max_tokens(name, self.request) for name in names)
        self._gateway.limiter.acquire(self._key.id, self._key.rpm, self._key.tpm, tokens)
        self._held_tokens = tokens
        self._reservation = self._gateway.store.reserve(self._key, max(costs[name] for name in names))
        return names

    def worst_cost(self, name: str) -> int:
        deployment = self._gateway.config.deployments[name]
        return deployment.cost_nano(self._input_estimate, self._gateway.router.max_tokens(name, self.request))

    def finish(
        self,
        status: int,
        outcome: str,
        deployment: str | None = None,
        usage: object = None,
        output_text_length: int = 0,
        saved_nano: int = 0,
    ) -> None:
        if self._finished:
            return
        self._finished = True
        tokens_in = tokens_out = cost = 0
        estimated = False
        if deployment is not None:
            exact = _read_usage(usage)
            estimated = exact is None
            tokens_in, tokens_out = exact or (self._input_estimate, output_text_length // 3 + 1)
            cost = self._gateway.config.deployments[deployment].cost_nano(tokens_in, tokens_out)
        self._cost_nano = cost

        self._gateway.limiter.adjust_tokens(self._key.id, self._held_tokens - tokens_in - tokens_out)
        seconds = time.perf_counter() - self._started
        self._gateway.store.settle(
            self._reservation,
            RequestRecord(
                id=self.id,
                key_id=self._key.id,
                route=self.request.model,
                deployment=deployment,
                status=status,
                outcome=outcome,
                attempts=self.trace.attempts,
                input_tokens=tokens_in,
                output_tokens=tokens_out,
                usage_estimated=estimated,
                cost_nano=cost,
                latency_ms=round(seconds * 1000),
                saved_nano=saved_nano,
            ),
        )
        metrics = self._gateway.metrics
        metrics.requests.labels(self.request.model, outcome).inc()
        metrics.latency.labels(self.request.model).observe(seconds)
        if deployment is not None:
            metrics.tokens.labels(deployment, "input").inc(tokens_in)
            metrics.tokens.labels(deployment, "output").inc(tokens_out)
            metrics.cost.labels(deployment).inc(cost / NANO)

    def headers(self, deployment: str) -> dict[str, str]:
        tried = sum(a["outcome"] != "skipped_unhealthy" for a in self.trace.attempts)
        return {
            "x-request-id": self.id,
            "x-gateway-deployment": deployment,
            "x-gateway-attempts": str(tried),
        }


class MeteredStream(StreamingResponse):
    """Sends a stream to the client and settles the bill however the stream ends."""

    def __init__(self, call: Call, stream: OpenStream) -> None:
        self._call = call
        self._stream = stream
        self._usage: object = None
        self._text_length = 0
        self._outcome = "client_disconnected"
        headers = {**call.headers(stream.deployment), "cache-control": "no-cache"}
        super().__init__(self._events(), media_type="text/event-stream", headers=headers)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        except ClientDisconnect:
            pass
        finally:
            # Settling here rather than in the generator matters: a generator whose client left
            # before the first byte never runs, so a ``finally`` inside it would never run either.
            self._call.finish(200, self._outcome, self._stream.deployment, self._usage, self._text_length)
            await self._stream.aclose()

    async def _events(self) -> AsyncGenerator[str]:
        wants_usage = self._call.request.wants_usage_chunk
        try:
            async for chunk in self._stream.chunks():
                self._usage = chunk.get("usage") or self._usage
                for choice in chunk.get("choices") or []:
                    self._text_length += _output_length(choice.get("delta") or {})
                if not wants_usage:
                    chunk = {name: value for name, value in chunk.items() if name != "usage"}
                    if not chunk.get("choices"):
                        continue
                yield _sse(chunk)
        except ProviderError:
            # Part of the answer has been sent, so switching provider now would splice two answers.
            self._outcome = "broken_stream"
            message = "The provider stopped before finishing the answer."
            yield _sse(GatewayError(502, "broken_stream", message).body())
            return
        self._outcome = "ok"
        yield "data: [DONE]\n\n"


def _sse(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _output_length(message: dict[str, Any]) -> int:
    """Characters the model wrote, for estimating tokens when the provider doesn't report usage."""
    written = [message.get("content"), message.get("reasoning_content")]
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        written += [function.get("name"), function.get("arguments")]
    return sum(len(text) for text in written if isinstance(text, str))


def _read_usage(usage: object) -> tuple[int, int] | None:
    if not isinstance(usage, dict):
        return None
    counts = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if all(isinstance(count, int) and count >= 0 for count in counts):
        return counts  # type: ignore[return-value]
    return None


def _bearer(request: Request) -> str:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


async def _read_body(request: Request) -> bytes:
    body = bytearray()
    async for part in request.stream():
        body += part
        if len(body) > MAX_BODY_BYTES:
            raise GatewayError(413, "body_too_large", f"The request body is over {MAX_BODY_BYTES} bytes.")
    return bytes(body)


def describe(error: ValidationError | RequestValidationError) -> str:
    problems = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in error.errors()[:5]]
    return "; ".join(problems)


client_api = APIRouter()


# These are async although they never wait: FastAPI runs plain functions in a thread, which costs more.
async def _gateway(request: Request) -> Gateway:
    gateway: Gateway = request.app.state.gateway
    return gateway


GatewayDep = Annotated[Gateway, Depends(_gateway)]


async def _client_key(request: Request, gateway: GatewayDep) -> ApiKey:
    key = gateway.store.find_key(_bearer(request))
    if key is None:
        raise GatewayError(401, "invalid_api_key", "Unknown or revoked API key.")
    return key


KeyDep = Annotated[ApiKey, Depends(_client_key)]


@client_api.post("/v1/chat/completions")
async def chat_completions(request: Request, gateway: GatewayDep, key: KeyDep) -> Response:
    # The body is read here, after the key check, so strangers cannot make the gateway parse it.
    try:
        chat = ChatRequest.model_validate_json(await _read_body(request))
    except ValidationError as error:
        raise GatewayError(400, "invalid_request", describe(error)) from error
    if chat.model not in gateway.config.routes:
        raise GatewayError(404, "model_not_found", f"There is no model called '{chat.model}' here.")
    if key.routes is not None and chat.model not in key.routes:
        raise GatewayError(403, "model_not_allowed", f"This key may not use '{chat.model}'.")

    call = Call(gateway, key, chat)
    try:
        if answer := call.reuse():
            remaining = gateway.store.remaining_nano(key)
            would_have_paid = remaining is None or call.worst_cost(answer.deployment) <= remaining
            call.finish(200, "reused", saved_nano=answer.cost_nano if would_have_paid else 0)
            headers = {**call.headers(answer.deployment), "x-gateway-reused": "true"}
            return Response(answer.body, media_type="application/json", headers=headers)
        names = call.admit()
        if chat.stream:
            stream = await gateway.router.open_stream(chat, names, call.trace)
            return MeteredStream(call, stream)
        deployment, body = await gateway.router.complete(chat, names, call.trace)
    except GatewayError as error:
        call.finish(error.status, error.code)
        raise
    except BaseException:
        call.finish(500, "aborted")
        raise
    call.finish(
        200, "ok", deployment, body.get("usage"), _output_length(body["choices"][0].get("message") or {})
    )
    response = JSONResponse(body, headers=call.headers(deployment))
    call.keep(deployment, body, bytes(response.body))
    return response


@client_api.get("/v1/models")
async def list_models(gateway: GatewayDep, key: KeyDep) -> dict[str, Any]:
    names = [name for name in gateway.config.routes if key.routes is None or name in key.routes]
    return {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "gateway"} for n in names]}


async def _require_admin(request: Request) -> None:
    expected: str = request.app.state.admin_key
    lockout: Lockout = request.app.state.lockout
    address = request.client.host if request.client else ""
    lockout.check(address)
    given = _bearer(request)
    if not hmac.compare_digest(given.encode(), expected.encode()):
        if given:
            lockout.failed(address)
        raise GatewayError(401, "invalid_admin_key", "The admin key is wrong or missing.")


admin_api = APIRouter(prefix="/admin", dependencies=[Depends(_require_admin)])


class NewKey(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=100)
    routes: list[str] | None = None
    requests_per_minute: int | None = Field(default=None, gt=0, le=10**9)
    tokens_per_minute: int | None = Field(default=None, gt=0, le=10**9)
    monthly_budget_usd: Decimal | None = Field(default=None, ge=0, le=1_000_000)


def _dollars(nano: int | None) -> float | None:
    return None if nano is None else nano / NANO


def add_key(config: GatewayConfig, store: Store, new: NewKey) -> tuple[str, str]:
    unknown = set(new.routes or []) - set(config.routes)
    if unknown:
        raise GatewayError(400, "unknown_route", f"Unknown routes: {', '.join(sorted(unknown))}.")
    budget = None if new.monthly_budget_usd is None else int(new.monthly_budget_usd * NANO)
    return store.create_key(new.name, new.routes, new.requests_per_minute, new.tokens_per_minute, budget)


@admin_api.post("/keys", status_code=201)
async def create_key(new: NewKey, gateway: GatewayDep) -> dict[str, Any]:
    key_id, secret = add_key(gateway.config, gateway.store, new)
    return {"id": key_id, "key": secret}


@admin_api.get("/keys")
async def list_keys(gateway: GatewayDep) -> list[dict[str, Any]]:
    return [
        {
            "id": k["id"],
            "name": k["name"],
            "routes": k["routes"],
            "requests_per_minute": k["rpm"],
            "tokens_per_minute": k["tpm"],
            "monthly_budget_usd": _dollars(k["budget_nano"]),
            "spent_usd": _dollars(k["spent_nano"]),
            "reserved_usd": _dollars(k["reserved_nano"]),
            "saved_usd": _dollars(k["saved_nano"]),
            "created_at": k["created_at"],
            "revoked_at": k["revoked_at"],
        }
        for k in gateway.store.list_keys()
    ]


@admin_api.delete("/keys/{key_id}", status_code=204)
async def revoke_key(key_id: str, gateway: GatewayDep) -> None:
    if not gateway.store.revoke_key(key_id):
        raise GatewayError(404, "key_not_found", "There is no active key with that id.")


@admin_api.get("/requests")
async def recent_requests(
    gateway: GatewayDep, limit: Annotated[int, Query(ge=1, le=500)] = 50
) -> list[dict[str, Any]]:
    rows = gateway.store.recent_requests(limit)
    return [{**row, "cost_usd": _dollars(row.pop("cost_nano"))} for row in rows]


@admin_api.get("/usage")
async def usage(gateway: GatewayDep, days: Annotated[int, Query(ge=1, le=366)] = 30) -> list[dict[str, Any]]:
    rows = gateway.store.usage_by_day(days)
    return [{**row, "cost_usd": _dollars(row.pop("cost_nano"))} for row in rows]


@admin_api.get("/deployments")
async def deployments(gateway: GatewayDep) -> dict[str, Any]:
    return {
        "routes": {name: route.deployments for name, route in gateway.config.routes.items()},
        "deployments": [
            {
                "name": name,
                "provider": d.provider,
                "model": d.model,
                "state": gateway.router.breakers[name].state,
                "key_missing": d.api_key_env is not None and not d.api_key(),
                "input_usd_per_mtok": float(d.input_usd_per_mtok),
                "output_usd_per_mtok": float(d.output_usd_per_mtok),
            }
            for name, d in gateway.config.deployments.items()
        ],
    }


ops_api = APIRouter()


@ops_api.get("/healthz")
async def healthz(gateway: GatewayDep) -> dict[str, str]:
    gateway.store.check()
    return {"status": "ok"}


@ops_api.get("/metrics")
async def metrics(gateway: GatewayDep) -> Response:
    return Response(generate_latest(gateway.metrics.registry), media_type=CONTENT_TYPE_LATEST)


@ops_api.get("/", include_in_schema=False)
async def home() -> RedirectResponse:
    return RedirectResponse("/dashboard")


@ops_api.get("/dashboard")
async def dashboard() -> FileResponse:
    return FileResponse(_STATIC / "dashboard.html", headers=_PAGE_HEADERS)


@ops_api.get("/dashboard.{kind}")
async def dashboard_asset(kind: str) -> FileResponse:
    if kind not in ("js", "css"):
        raise GatewayError(404, "not_found", "Not found.")
    return FileResponse(_STATIC / f"dashboard.{kind}", headers=_PAGE_HEADERS)


async def _forget_answers(answers: AnswerCache) -> None:
    while True:
        await asyncio.sleep(60)
        answers.drop_expired()


async def _trim_daily(store: Store, days: int) -> None:
    while True:
        try:
            store.forget_requests(days)
        except sqlite3.Error:
            log.exception("old requests could not be deleted")
        await asyncio.sleep(24 * 60 * 60)


def create_app(
    config: GatewayConfig,
    admin_key: str,
    store: Store | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> FastAPI:
    if len(admin_key) < MIN_ADMIN_KEY_LENGTH:
        raise ValueError(f"the admin key must have at least {MIN_ADMIN_KEY_LENGTH} characters")
    store = store or Store(config.database)
    providers = {name: build_provider(d) for name, d in config.deployments.items()}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        store.take_over()
        days = config.keep_requests_days
        chores = [asyncio.create_task(_forget_answers(app.state.gateway.answers))]
        if days:
            chores.append(asyncio.create_task(_trim_daily(store, days)))
        yield
        for chore in chores:
            chore.cancel()
        await asyncio.gather(*(provider.aclose() for provider in providers.values()))
        store.close()

    app = FastAPI(title="LLM gateway", lifespan=lifespan)
    app.state.gateway = Gateway(config, store, providers, sleep)
    app.state.admin_key = admin_key
    app.state.lockout = Lockout()

    @app.exception_handler(GatewayError)
    async def on_gateway_error(_: Request, error: GatewayError) -> JSONResponse:
        headers = {} if error.retry_after is None else {"retry-after": str(int(error.retry_after) + 1)}
        return JSONResponse(error.body(), status_code=error.status, headers=headers)

    @app.exception_handler(sqlite3.Error)
    async def on_database_error(_: Request, error: sqlite3.Error) -> JSONResponse:
        log.error("database failure", exc_info=error)
        failure = GatewayError(503, "database_unavailable", "The gateway's database isn't working.")
        return JSONResponse(failure.body(), status_code=503)

    @app.exception_handler(RequestValidationError)
    async def on_invalid(_: Request, error: RequestValidationError) -> JSONResponse:
        body = GatewayError(400, "invalid_request", describe(error)).body()
        return JSONResponse(body, status_code=400)

    app.include_router(client_api)
    app.include_router(admin_api)
    app.include_router(ops_api)
    return app
