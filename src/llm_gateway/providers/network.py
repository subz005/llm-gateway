"""The machine's proxy and certificate settings.

aiohttp can read these itself, but it would look them up for every request in a background thread, skip
proxies it can't use without failing, and send logins found in ``.netrc`` to providers.
"""

from __future__ import annotations

import os
import ssl
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass

import certifi


def find_proxy(url: str) -> str | None:
    """The proxy this address must be reached through, if any. Read once, when the gateway starts."""
    address = urlsplit(url)
    proxies = getproxies()
    proxy = proxies.get(address.scheme) or proxies.get("all")
    if not proxy or proxy_bypass(address.hostname or ""):
        return None
    if "://" not in proxy:
        proxy = f"http://{proxy}"
    scheme = urlsplit(proxy).scheme
    if scheme != "http":
        raise ValueError(
            f"{scheme} proxies are not supported. Use an http:// one, or list the host in NO_PROXY."
        )
    return proxy


def tls_context() -> ssl.SSLContext:
    """Trust certifi's certificates, or the ones named by SSL_CERT_FILE or SSL_CERT_DIR."""
    if file := os.environ.get("SSL_CERT_FILE"):
        return ssl.create_default_context(cafile=file)
    if folder := os.environ.get("SSL_CERT_DIR"):
        return ssl.create_default_context(capath=folder)
    return ssl.create_default_context(cafile=certifi.where())
