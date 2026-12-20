"""How calls leave the machine: keys, proxies, login files and certificates."""

from __future__ import annotations

import asyncio
import ssl
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import certifi
import pytest

from fakes import FakeProvider, Server
from llm_gateway.config import Deployment
from llm_gateway.errors import ProviderError
from llm_gateway.providers import build_provider
from llm_gateway.schemas import ChatRequest


def call(base_url: str, api_key_env: str | None = None) -> dict[str, Any]:
    prices = {"input_usd_per_mtok": 1, "output_usd_per_mtok": 1}
    deployment = Deployment.model_validate(
        {"provider": "openai", "base_url": base_url, "model": "m", "api_key_env": api_key_env, **prices}
    )
    request = ChatRequest.model_validate({"model": "m", "messages": [{"role": "user", "content": "Hi"}]})

    async def run() -> dict[str, Any]:
        provider = build_provider(deployment)
        try:
            return await provider.complete(request, 5)
        finally:
            await provider.aclose()

    return asyncio.run(run())


@pytest.fixture(autouse=True)
def plain_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)


def test_a_key_read_from_a_file_may_end_in_a_newline(
    servers: Callable[[Any], Server], monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FakeProvider()
    monkeypatch.setenv("SOME_KEY", "sk-secret\r\n")
    call(servers(provider.app()).url + "/v1", "SOME_KEY")
    assert provider.headers[0]["authorization"] == "Bearer sk-secret"


def test_a_key_that_cannot_be_sent_is_a_provider_failure(
    servers: Callable[[Any], Server], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOME_KEY", "sk\nsecret")
    with pytest.raises(ProviderError) as caught:
        call(servers(FakeProvider().app()).url, "SOME_KEY")
    assert "secret" not in caught.value.message


def test_an_impossible_address_is_a_provider_failure() -> None:
    with pytest.raises(ProviderError):
        call(f"http://{'a' * 70}.invalid/v1")


@pytest.mark.parametrize("key_env", [None, "SOME_KEY"])
def test_login_files_are_ignored(
    servers: Callable[[Any], Server], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, key_env: str | None
) -> None:
    netrc = tmp_path / "netrc"
    netrc.write_text("default login someone password hunter2\n")
    monkeypatch.setenv("NETRC", str(netrc))
    monkeypatch.setenv("SOME_KEY", "sk-secret")
    provider = FakeProvider()
    call(servers(provider.app()).url + "/v1", key_env)
    assert provider.headers[0].get("authorization") == ("Bearer sk-secret" if key_env else None)


def as_proxy(app: Any) -> Any:
    """Proxies are asked for a whole address. Not every server parser cuts it down to the path."""

    async def proxy(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            scope = {**scope, "path": urlsplit(scope["path"]).path}
        await app(scope, receive, send)

    return proxy


@pytest.mark.parametrize("variable", ["HTTP_PROXY", "ALL_PROXY"])
def test_calls_go_through_the_proxy(
    servers: Callable[[Any], Server], monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    proxy = FakeProvider()
    monkeypatch.setenv(variable, servers(as_proxy(proxy.app())).url)
    call("http://provider.invalid/v1")
    assert proxy.headers[0]["host"] == "provider.invalid"


def test_no_proxy_is_respected(servers: Callable[[Any], Server], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    assert call(servers(FakeProvider().app()).url + "/v1")["choices"]


def test_a_proxy_that_cannot_be_used_is_refused_rather_than_bypassed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:9")
    with pytest.raises(ValueError, match="socks5"):
        call("http://provider.invalid/v1")


def test_certificates_come_with_the_gateway_unless_replaced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from llm_gateway.providers.network import tls_context

    bundled = ssl.create_default_context(cafile=certifi.where())
    assert len(tls_context().get_ca_certs()) == len(bundled.get_ca_certs())
    first = Path(certifi.where()).read_text(encoding="utf-8").split("-----END CERTIFICATE-----")[0]
    (tmp_path / "one.pem").write_text(first + "-----END CERTIFICATE-----\n", encoding="utf-8")
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "one.pem"))
    assert len(tls_context().get_ca_certs()) == 1
