"""The part of OpenAI's chat completions request that the gateway accepts.

Unknown fields are rejected rather than ignored: a silently dropped setting is hard to debug.
"""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import Capability


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TextPart(_Model):
    type: Literal["text"]
    text: str


class Message(_Model):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[TextPart] | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None

    def text(self) -> str:
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        return "".join(part.text for part in self.content)


class StreamOptions(_Model):
    include_usage: bool = False


class ChatRequest(_Model):
    model: str
    messages: list[Message] = Field(min_length=1)
    stream: bool = False
    stream_options: StreamOptions | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    max_completion_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    stop: str | list[str] | None = None
    seed: int | None = None
    n: Literal[1] = 1
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None = None
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None

    @model_validator(mode="after")
    def _can_be_sent_on(self) -> Self:
        self.model_dump_json()  # raises a ValueError when tools or schemas are nested too deeply
        return self

    @property
    def requested_max_tokens(self) -> int | None:
        return self.max_completion_tokens or self.max_tokens

    @property
    def wants_usage_chunk(self) -> bool:
        return bool(self.stream_options and self.stream_options.include_usage)

    def needs(self) -> set[Capability]:
        """Capabilities a deployment must have to serve this request."""
        needed: set[Capability] = set()
        if self.tools or any(m.role == "tool" or m.tool_calls for m in self.messages):
            needed.add("tools")
        kind = (self.response_format or {}).get("type")
        if kind == "json_object":
            needed.add("json_object")
        elif kind == "json_schema":
            needed.add("json_schema")
        return needed

    def estimated_input_tokens(self) -> int:
        """A deliberately high guess, used only to reserve budget before the real count is known.

        English averages about four bytes per token; dividing by three leaves headroom.
        """
        extra = self.model_dump_json(include={"tools", "response_format"}, exclude_none=True)
        size = len(extra.encode()) if self.tools or self.response_format else 0
        size += sum(len(m.model_dump_json(exclude_none=True).encode()) for m in self.messages)
        return size // 3 + 1
