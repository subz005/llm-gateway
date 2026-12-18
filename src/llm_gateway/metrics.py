"""Prometheus metrics. Labels never include key names or anything a user typed."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Histogram


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "gateway_requests", "Requests answered", ["route", "outcome"], registry=self.registry
        )
        self.attempts = Counter(
            "gateway_upstream_attempts",
            "Calls to providers, and deployments skipped",
            ["deployment", "outcome"],
            registry=self.registry,
        )
        self.tokens = Counter(
            "gateway_tokens", "Tokens used", ["deployment", "direction"], registry=self.registry
        )
        self.cost = Counter("gateway_cost_usd", "Spend in dollars", ["deployment"], registry=self.registry)
        self.latency = Histogram(
            "gateway_request_seconds",
            "Time to a complete answer",
            ["route"],
            buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120),
            registry=self.registry,
        )
