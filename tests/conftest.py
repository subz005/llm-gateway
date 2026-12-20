from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest

from fakes import FakeProvider, Server
from llm_gateway.app import create_app
from llm_gateway.config import GatewayConfig

ADMIN_KEY = "admin-key-for-tests"


@dataclass
class World:
    """Two fake providers and a gateway, all talking over real HTTP."""

    primary: FakeProvider
    backup: FakeProvider
    client: httpx.Client
    url: str
    app: Any
    backup_url: str

    def admin(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        headers = {"authorization": f"Bearer {ADMIN_KEY}"}
        return self.client.request(method, f"/admin{path}", headers=headers, **kwargs)

    def new_key(self, **options: Any) -> dict[str, str]:
        """Create a key and return the header that uses it."""
        response = self.admin("POST", "/keys", json={"name": "test", **options})
        assert response.status_code == 201, response.text
        return {"authorization": f"Bearer {response.json()['key']}"}

    def chat(self, key: dict[str, str], model: str = "smart", **options: Any) -> httpx.Response:
        body = {"model": model, "messages": [{"role": "user", "content": "Hi"}], **options}
        return self.client.post("/v1/chat/completions", json=body, headers=key)

    def ledger(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = self.admin("GET", "/requests").json()
        return rows

    def keys(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = self.admin("GET", "/keys").json()
        return rows


@pytest.fixture
def servers() -> Iterator[Callable[[Any], Server]]:
    running: list[Server] = []

    def start(app: Any) -> Server:
        server = Server(app).start()
        running.append(server)
        return server

    yield start
    for server in reversed(running):
        server.stop()


@pytest.fixture
def world(
    servers: Callable[[Any], Server], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[World]:
    monkeypatch.setenv("PRIMARY_KEY", "sk-primary")
    monkeypatch.setenv("CLAUDE_KEY", "sk-claude")
    primary, backup = FakeProvider(), FakeProvider(words=["Backup", " here", "!"])
    primary_url, backup_url = servers(primary.app()).url, servers(backup.app()).url
    timeouts = {"first_token_timeout_s": 0.6, "timeout_s": 1.5}
    config = GatewayConfig.model_validate(
        {
            "database": str(tmp_path / "gateway.db"),
            "breaker": {"failure_threshold": 3, "cooldown_s": 0.5},
            "deployments": {
                "primary": {
                    "provider": "openai",
                    "base_url": f"{primary_url}/v1/",
                    "api_key_env": "PRIMARY_KEY",
                    "model": "big",
                    "input_usd_per_mtok": 1000,
                    "output_usd_per_mtok": 2000,
                    "default_max_tokens": 100,
                    "max_tokens_limit": 500,
                    "supports": ["tools"],
                    **timeouts,
                },
                "backup": {
                    "provider": "openai",
                    "base_url": f"{backup_url}/v1/",
                    "model": "small",
                    "input_usd_per_mtok": 0,
                    "output_usd_per_mtok": 0,
                    **timeouts,
                },
                "claude": {
                    "provider": "anthropic",
                    "base_url": primary_url,
                    "api_key_env": "CLAUDE_KEY",
                    "model": "claude-opus-5-5",
                    "input_usd_per_mtok": 4,
                    "output_usd_per_mtok": 20,
                    "supports": ["json_schema"],
                    **timeouts,
                },
            },
            "routes": {
                "smart": {"deployments": ["primary", "backup"]},
                "thrifty": {"deployments": ["primary", "backup"], "downgrade_when_over_budget": True},
                "primary-only": {"deployments": ["primary"]},
                "reusing": {"deployments": ["primary", "backup"], "reuse_answers_for_s": 60},
                "claude": {"deployments": ["claude"]},
                "claude-then-backup": {"deployments": ["claude", "backup"]},
            },
        }
    )
    app = create_app(config, ADMIN_KEY)
    server = servers(app)
    with httpx.Client(base_url=server.url, timeout=15) as client:
        yield World(primary, backup, client, server.url, app, backup_url)
