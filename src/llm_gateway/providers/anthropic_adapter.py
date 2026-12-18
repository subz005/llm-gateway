"""Claude, through Anthropic's SDK, translated to and from OpenAI's format.

Some settings cannot be carried over: current Claude models reject sampling settings and have no seed,
so temperature, top_p and seed are left out.
"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator
from typing import Any

import anthropic
import httpx2

from ..config import Deployment
from ..errors import ProviderError
from ..schemas import ChatRequest
from .base import Json, parse_retry_after

_FINISH = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "refusal": "content_filter",
    "model_context_window_exceeded": "length",
}


class AnthropicProvider:
    def __init__(self, deployment: Deployment) -> None:
        self._deployment = deployment
        self._client: anthropic.AsyncAnthropic | None = None

    def _connect(self) -> anthropic.AsyncAnthropic:
        if self._client is None:
            key = self._deployment.api_key()
            if not key:
                raise ProviderError(f"{self._deployment.api_key_env} is not set", status=401)
            # The router decides about retries, so the SDK's own are turned off.
            self._client = anthropic.AsyncAnthropic(
                api_key=key,
                base_url=self._deployment.base_url,
                max_retries=0,
                timeout=self._deployment.timeout_s,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()

    def _params(self, request: ChatRequest, max_tokens: int) -> dict[str, Any]:
        system = "\n\n".join(m.text() for m in request.messages if m.role in ("system", "developer"))
        params: dict[str, Any] = {
            "model": self._deployment.model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": m.role, "content": m.text()}
                for m in request.messages
                if m.role in ("user", "assistant")
            ],
        }
        if system:
            params["system"] = system
        if request.stop:
            params["stop_sequences"] = [request.stop] if isinstance(request.stop, str) else request.stop
        output: dict[str, Any] = {}
        if request.reasoning_effort:
            lowest = request.reasoning_effort in ("none", "minimal")
            output["effort"] = "low" if lowest else request.reasoning_effort
        if request.response_format and request.response_format.get("type") == "json_schema":
            schema = request.response_format.get("json_schema", {}).get("schema")
            if not isinstance(schema, dict):
                raise ProviderError("response_format.json_schema.schema is missing", status=400)
            output["format"] = {"type": "json_schema", "schema": schema}
        if output:
            params["output_config"] = output
        return params

    async def complete(self, request: ChatRequest, max_tokens: int) -> Json:
        params = self._params(request, max_tokens)
        try:
            message = await self._connect().messages.create(**params)
        except anthropic.APIError as error:
            raise _translate(error) from error
        text = "".join(block.text for block in message.content if block.type == "text")
        return {
            "id": message.id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": message.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": _FINISH.get(message.stop_reason or "", "stop"),
                }
            ],
            "usage": _usage(_input_tokens(message.usage), message.usage.output_tokens),
        }

    async def stream(self, request: ChatRequest, max_tokens: int) -> AsyncGenerator[Json]:
        params = self._params(request, max_tokens)
        base: Json = {"object": "chat.completion.chunk", "created": int(time.time())}
        input_tokens = output_tokens = 0
        finished = False
        try:
            async with await self._connect().messages.create(**params, stream=True) as events:
                async for event in events:
                    if event.type == "message_start":
                        base |= {"id": event.message.id, "model": event.message.model}
                        input_tokens = _input_tokens(event.message.usage)
                        yield base | _choice({"role": "assistant", "content": ""})
                    elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                        yield base | _choice({"content": event.delta.text})
                    elif event.type == "message_delta":
                        output_tokens = event.usage.output_tokens
                        yield base | _choice({}, _FINISH.get(event.delta.stop_reason or "", "stop"))
                    elif event.type == "message_stop":
                        finished = True
        except anthropic.APIError as error:
            raise _translate(error) from error
        except httpx2.HTTPError as error:
            # The SDK lets its HTTP library's errors through once a stream has started.
            raise ProviderError(f"{type(error).__name__}: {error}") from error
        if not finished:
            raise ProviderError("the provider closed the stream before finishing")
        yield base | {"choices": [], "usage": _usage(input_tokens, output_tokens)}


def _choice(delta: Json, finish_reason: str | None = None) -> Json:
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}


def _input_tokens(usage: anthropic.types.Usage) -> int:
    return (
        usage.input_tokens + (usage.cache_creation_input_tokens or 0) + (usage.cache_read_input_tokens or 0)
    )


def _usage(input_tokens: int, output_tokens: int) -> Json:
    return {
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def _translate(error: anthropic.APIError) -> ProviderError:
    if isinstance(error, anthropic.APIStatusError):
        return ProviderError(
            error.message,
            # An error event inside a stream arrives on a response whose own status is 200.
            status=error.status_code if error.status_code >= 400 else None,
            retry_after=parse_retry_after(error.response.headers.get("retry-after")),
        )
    return ProviderError(f"{type(error).__name__}: {error.message}")
