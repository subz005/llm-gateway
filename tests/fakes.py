"""Fake providers that run as real HTTP servers, so tests cover sockets, timeouts and broken streams."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route


class Server:
    """Runs an ASGI app on a free port in a background thread."""

    def __init__(self, app: Any) -> None:
        config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error", ws="none")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def start(self) -> Server:
        self._thread.start()
        deadline = time.monotonic() + 10
        while not self._server.started:
            if time.monotonic() > deadline or not self._thread.is_alive():
                raise RuntimeError("test server did not start")
            time.sleep(0.01)
        self.port = self._server.servers[0].sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        return self

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5)
        if self._thread.is_alive():
            self._server.force_exit = True
            self._thread.join(timeout=5)


@dataclass
class FakeProvider:
    """Answers like OpenAI on one path and like Anthropic on the other. Tests change the fields."""

    words: list[str] = field(default_factory=lambda: ["Hello", " there"])
    statuses: list[int] = field(default_factory=list)  # one per call; 200 once it runs out
    retry_after: str | None = None
    location: str | None = None  # sent with every failure, to imitate a redirect
    delay: float = 0
    chunk_delay: float = 0
    break_after: int | None = None  # drop the connection after this many words
    report_usage: bool = True
    stop_reason: str = "end_turn"
    calls: list[dict[str, Any]] = field(default_factory=list)
    headers: list[dict[str, str]] = field(default_factory=list)
    streams_cancelled: int = 0
    raw_reply: dict[str, Any] | None = None  # sent as it is, to imitate a provider gone wrong

    @property
    def usage(self) -> tuple[int, int]:
        return 10, len(self.words)

    def app(self) -> Starlette:
        return Starlette(
            routes=[
                Route("/v1/chat/completions", self._openai, methods=["POST"]),
                Route("/v1/messages", self._anthropic, methods=["POST"]),
            ]
        )

    async def _next(self, request: Request) -> tuple[dict[str, Any], Response | None]:
        body = await request.json()
        self.calls.append(body)
        self.headers.append(dict(request.headers))
        if self.delay:
            await asyncio.sleep(self.delay)
        status = self.statuses.pop(0) if self.statuses else 200
        if status == 200:
            return body, None
        headers = {"retry-after": self.retry_after} if self.retry_after else {}
        if self.location:
            headers["location"] = self.location
        error = {"type": "error", "error": {"type": "api_error", "message": f"fake {status}"}}
        return body, JSONResponse(error, status_code=status, headers=headers)

    async def _words(self) -> AsyncIterator[str]:
        try:
            for index, word in enumerate(self.words):
                if index == self.break_after:
                    raise ConnectionError("the fake provider drops the connection")
                yield word
                await asyncio.sleep(self.chunk_delay)
        except (asyncio.CancelledError, GeneratorExit):
            self.streams_cancelled += 1
            raise

    async def _openai(self, request: Request) -> Response:
        body, failure = await self._next(request)
        if failure:
            return failure
        if self.raw_reply is not None:
            if not body.get("stream"):
                return JSONResponse(self.raw_reply)
            data = f"data: {json.dumps(self.raw_reply)}\n\ndata: [DONE]\n\n"
            return Response(data, media_type="text/event-stream")
        usage = {"prompt_tokens": self.usage[0], "completion_tokens": self.usage[1], "total_tokens": 0}
        base = {"id": "chatcmpl-1", "model": body["model"], "created": 1}
        if not body.get("stream"):
            message = {"role": "assistant", "content": "".join(self.words)}
            reply = base | {
                "object": "chat.completion",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            }
            return JSONResponse(reply | ({"usage": usage} if self.report_usage else {}))

        async def events() -> AsyncIterator[str]:
            def chunk(delta: dict[str, Any], finish: str | None = None) -> str:
                choice = {"index": 0, "delta": delta, "finish_reason": finish}
                return f"data: {json.dumps(base | {'choices': [choice]})}\n\n"

            yield chunk({"role": "assistant", "content": ""})
            async for word in self._words():
                yield chunk({"content": word})
            yield chunk({}, "stop")
            if self.report_usage:
                yield f"data: {json.dumps(base | {'choices': [], 'usage': usage})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    async def _anthropic(self, request: Request) -> Response:
        body, failure = await self._next(request)
        if failure:
            return failure
        message = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": self.usage[0], "output_tokens": 0},
        }
        if not body.get("stream"):
            content = [
                {"type": "thinking", "thinking": "", "signature": "s"},
                {"type": "text", "text": "".join(self.words)},
            ]
            usage = {"input_tokens": self.usage[0], "output_tokens": self.usage[1]}
            return JSONResponse(
                message | {"content": content, "stop_reason": self.stop_reason, "usage": usage}
            )

        async def events() -> AsyncIterator[str]:
            def event(kind: str, **data: Any) -> str:
                return f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n"

            yield event("message_start", message=message)
            yield event("content_block_start", index=0, content_block={"type": "text", "text": ""})
            async for word in self._words():
                delta = {"type": "text_delta", "text": word}
                yield event("content_block_delta", index=0, delta=delta)
            yield event("content_block_stop", index=0)
            yield event(
                "message_delta",
                delta={"stop_reason": self.stop_reason, "stop_sequence": None},
                usage={"output_tokens": self.usage[1]},
            )
            yield event("message_stop")

        return StreamingResponse(events(), media_type="text/event-stream")
