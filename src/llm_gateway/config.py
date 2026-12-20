"""Gateway configuration, loaded from a YAML file. Secrets are named there but read from the environment."""

from __future__ import annotations

import os
from decimal import Decimal
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Capability = Literal["tools", "json_object", "json_schema"]
ProviderKind = Literal["openai", "anthropic"]

_PICO_PER_MTOK_DOLLAR = 1_000_000  # $1 per million tokens is 1e-6 dollars, or 1e6 picodollars, per token


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Deployment(Strict):
    """One model at one provider."""

    provider: ProviderKind
    model: str
    base_url: str | None = None
    api_key_env: str | None = None
    input_usd_per_mtok: Decimal = Field(ge=0)
    output_usd_per_mtok: Decimal = Field(ge=0)
    default_max_tokens: int = Field(default=1024, gt=0)
    max_tokens_limit: int = Field(default=16_000, gt=0)
    max_tokens_param: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    first_token_timeout_s: float = Field(default=30, gt=0)
    timeout_s: float = Field(default=120, gt=0)
    supports: frozenset[Capability] = frozenset()

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.provider == "openai" and not self.base_url:
            raise ValueError("an 'openai' deployment needs a base_url")
        if self.provider == "anthropic":
            if not self.api_key_env:
                raise ValueError("an 'anthropic' deployment needs api_key_env")
            unsupported = self.supports - {"json_schema"}
            if unsupported:
                raise ValueError(f"the anthropic adapter does not translate {sorted(unsupported)}")
        if self.default_max_tokens > self.max_tokens_limit:
            raise ValueError("default_max_tokens is above max_tokens_limit")
        return self

    def api_key(self) -> str | None:
        # Keys read from a file often end in a newline, which can't be sent in a header.
        return os.environ.get(self.api_key_env, "").strip() or None if self.api_key_env else None

    def cost_nano(self, input_tokens: int, output_tokens: int) -> int:
        """Cost in whole nanodollars, rounded up. Integers keep the ledger exact."""
        pico_in = int(self.input_usd_per_mtok * _PICO_PER_MTOK_DOLLAR)
        pico_out = int(self.output_usd_per_mtok * _PICO_PER_MTOK_DOLLAR)
        return -(-(input_tokens * pico_in + output_tokens * pico_out) // 1000)


class Route(Strict):
    """The name clients ask for, and the deployments that can serve it, in order of preference."""

    deployments: list[str] = Field(min_length=1)
    downgrade_when_over_budget: bool = False
    reuse_answers_for_s: int | None = Field(default=None, gt=0, le=86_400)  # off unless set


class Breaker(Strict):
    failure_threshold: int = Field(default=3, gt=0)
    cooldown_s: float = Field(default=30, gt=0)


class GatewayConfig(Strict):
    database: str = "gateway.db"
    keep_requests_days: int | None = Field(default=None, ge=31)  # the dashboard shows the last 30
    retries_per_deployment: int = Field(default=1, ge=0, le=5)
    breaker: Breaker = Breaker()
    deployments: dict[str, Deployment] = Field(min_length=1)
    routes: dict[str, Route] = Field(min_length=1)

    @model_validator(mode="after")
    def _routes_exist(self) -> Self:
        for name, route in self.routes.items():
            unknown = set(route.deployments) - set(self.deployments)
            if unknown:
                raise ValueError(f"route '{name}' uses unknown deployments {sorted(unknown)}")
            if len(set(route.deployments)) != len(route.deployments):
                raise ValueError(f"route '{name}' lists a deployment twice")
        return self


def load_config(path: Path) -> GatewayConfig:
    with path.open(encoding="utf-8") as handle:
        return GatewayConfig.model_validate(yaml.safe_load(handle))
