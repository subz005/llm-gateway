"""Adapters that make every provider look like OpenAI's chat completions API."""

from __future__ import annotations

from ..config import Deployment
from .anthropic_adapter import AnthropicProvider
from .base import Provider
from .openai_adapter import OpenAIProvider


def build_provider(deployment: Deployment) -> Provider:
    if deployment.provider == "anthropic":
        return AnthropicProvider(deployment)
    return OpenAIProvider(deployment)


__all__ = ["Provider", "build_provider"]
