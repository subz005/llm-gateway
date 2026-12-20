"""OpenAI and everything that copies its API: llama.cpp, Ollama, vLLM, Groq, OpenRouter and others."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import Any, Literal

import httpx

from ..config import Deployment
from ..errors import ProviderError
from ..schemas import ChatRequest
from .base import Json, parse_retry_after


class OpenAIProvider:
    def __init__(self, deployment: Deployment) -> None:
        self._deployment = deployment
        self._client = httpx.AsyncClient(
            base_url=deployment.base_url or "",
            timeout=httpx.Timeout(deployment.timeout_s, connect=5),
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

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
            response = await self._client.post(
                "chat/completions", json=self._payload(request, max_tokens), headers=headers
            )
        except httpx.HTTPError as error:
            raise ProviderError(_describe(error)) from error
        if response.status_code != 200:
            raise _status_error(response)
        try:
            body = response.json()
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
            async with self._client.stream(
                "POST", "chat/completions", json=payload, headers=headers
            ) as response:
                if response.status_code != 200:
                    await response.aread()
                    raise _status_error(response)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line.removeprefix("data:").strip()
                    if data == "[DONE]":
                        return
                    yield _parse_chunk(data)
        except httpx.HTTPError as error:
            raise ProviderError(_describe(error)) from error
        raise ProviderError("the provider closed the stream before finishing")


def _parse_chunk(data: str) -> Json:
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


def _describe(error: httpx.HTTPError) -> str:
    return f"{type(error).__name__}: {error}" if str(error) else type(error).__name__


def _message(body: Any) -> str:
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        return str(error.get("message", ""))[:500]
    return str(error or "")[:500]


def _status_error(response: httpx.Response) -> ProviderError:
    try:
        detail = _message(response.json())
    except ValueError:
        detail = ""
    return ProviderError(
        detail or f"HTTP {response.status_code}",
        status=response.status_code,
        retry_after=parse_retry_after(response.headers.get("retry-after")),
    )
