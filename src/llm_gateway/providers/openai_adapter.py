"""OpenAI and everything that copies its API: llama.cpp, Ollama, vLLM, Groq, OpenRouter and others."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from contextlib import AbstractAsyncContextManager
from typing import Any, Literal

import aiohttp

from ..config import Deployment
from ..errors import ProviderError
from ..schemas import ChatRequest
from .base import Json, parse_retry_after
from .network import find_proxy, tls_context

# aiohttp raises a plain ValueError for an address or key that can't be put in a request.
_SEND_ERRORS = (aiohttp.ClientError, TimeoutError, ValueError)
_Reply = AbstractAsyncContextManager[aiohttp.ClientResponse]


class OpenAIProvider:
    def __init__(self, deployment: Deployment) -> None:
        self._deployment = deployment
        self._url = (deployment.base_url or "").rstrip("/") + "/chat/completions"
        self._proxy = find_proxy(self._url)
        self._tls = tls_context() if self._url.startswith("https:") else True
        self._session: aiohttp.ClientSession | None = None

    async def aclose(self) -> None:
        if self._session:
            await self._session.close()

    def _post(self, payload: Json, headers: dict[str, str]) -> _Reply:
        if self._session is None:  # it can only be created inside the running event loop
            self._session = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(limit=200, ssl=self._tls),
                cookie_jar=aiohttp.DummyCookieJar(),
                timeout=aiohttp.ClientTimeout(
                    total=None, sock_connect=5, sock_read=self._deployment.timeout_s
                ),
            )
        # A redirect could lead the API key to another server, so it counts as a failure.
        return self._session.post(
            self._url, json=payload, headers=headers, proxy=self._proxy, allow_redirects=False
        )

    def _headers(self) -> dict[str, str]:
        env = self._deployment.api_key_env
        if env is None:
            return {}
        key = self._deployment.api_key()
        if not key:
            raise ProviderError(f"{env} is not set", status=401)
        return {"Authorization": f"Bearer {key}"}

    def _payload(self, request: ChatRequest, max_tokens: int) -> Json:
        payload: Json = request.model_dump(
            exclude_none=True,
            exclude={"model", "stream", "stream_options", "max_tokens", "max_completion_tokens", "n"},
        )
        payload["model"] = self._deployment.model
        payload[self._deployment.max_tokens_param] = max_tokens
        return payload

    async def complete(self, request: ChatRequest, max_tokens: int) -> Json:
        headers = self._headers()
        try:
            async with self._post(self._payload(request, max_tokens), headers) as response:
                content = await response.read()
        except _SEND_ERRORS as error:
            raise ProviderError(_describe(error)) from error
        if response.status != 200:
            raise _status_error(response, content)
        try:
            body = json.loads(content)
        except ValueError as error:
            raise ProviderError("the provider sent a reply that is not JSON", status=502) from error
        if not isinstance(body, dict) or not body.get("choices") or not _well_formed(body, "message"):
            raise ProviderError("the provider sent a reply without usable choices", status=502)
        return body

    async def stream(self, request: ChatRequest, max_tokens: int) -> AsyncGenerator[Json]:
        payload = {
            **self._payload(request, max_tokens),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        headers = self._headers()
        try:
            async with self._post(payload, headers) as response:
                if response.status != 200:
                    raise _status_error(response, await response.read())
                async for line in _lines(response.content):
                    if not line.startswith(b"data:"):
                        continue
                    data = line.removeprefix(b"data:").strip()
                    if data == b"[DONE]":
                        return
                    yield _parse_chunk(data)
        except _SEND_ERRORS as error:
            raise ProviderError(_describe(error)) from error
        raise ProviderError("the provider closed the stream before finishing")


async def _lines(content: aiohttp.StreamReader) -> AsyncGenerator[bytes]:
    """Split a stream into lines. aiohttp's own ``readline`` refuses long ones."""
    unfinished = b""
    async for part in content.iter_any():
        unfinished += part
        if b"\n" in part:
            *lines, unfinished = unfinished.split(b"\n")
            for line in lines:
                yield line
    yield unfinished


def _parse_chunk(data: bytes) -> Json:
    try:
        chunk: Any = json.loads(data)
    except ValueError as error:
        raise ProviderError("the provider sent a chunk that is not JSON") from error
    if isinstance(chunk, dict) and "error" in chunk:
        raise ProviderError(f"the provider failed mid-stream: {_message(chunk)}")
    if not isinstance(chunk, dict) or not _well_formed(chunk, "delta"):
        raise ProviderError("the provider sent a malformed chunk")
    return chunk


def _well_formed(body: Json, part: Literal["message", "delta"]) -> bool:
    choices = body.get("choices") or []
    return isinstance(choices, list) and all(
        isinstance(choice, dict)
        and isinstance(choice.get(part) or {}, dict)
        and isinstance((choice.get(part) or {}).get("content") or "", str)
        and _are_tool_calls((choice.get(part) or {}).get("tool_calls") or [])
        for choice in choices
    )


def _are_tool_calls(calls: Any) -> bool:
    return isinstance(calls, list) and all(
        isinstance(call, dict) and isinstance(call.get("function") or {}, dict) for call in calls
    )


def _describe(error: Exception) -> str:
    if isinstance(error, ValueError) and not isinstance(error, aiohttp.ClientError):
        return "the request could not be sent: check the provider's address and API key"
    return f"{type(error).__name__}: {error}" if str(error) else type(error).__name__


def _message(body: Any) -> str:
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        return str(error.get("message", ""))[:500]
    return str(error or "")[:500]


def _status_error(response: aiohttp.ClientResponse, content: bytes) -> ProviderError:
    try:
        detail = _message(json.loads(content))
    except ValueError:
        detail = ""
    return ProviderError(
        detail or f"HTTP {response.status}",
        status=response.status,
        retry_after=parse_retry_after(response.headers.get("retry-after")),
    )
