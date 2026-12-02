"""What LLM calls cost, and a client wrapper that stops sending once a cap is reached.

Shared by every stage that calls a model (reading agent, describe, link, worked example), so one
price table and one way of counting tokens serve them all. Prices are USD per million tokens at
the rates recorded for SimPhysQA's annotation runs; a model without a recorded price can be given
its prices explicitly. Models on this computer cost nothing.
"""

from __future__ import annotations

from typing import Any

from traceforge.describe.llm import LLMClient, LLMRequest, LLMResponse

PRICES: dict[str, dict[str, float]] = {"gpt-5.6-sol": {"input": 4.0, "cached_input": 0.4, "output": 20.0}}
FREE_PROVIDERS = {"local", "template", "word-match"}  # nothing is billed (a local server, or no model)


def tokens(usage: dict[str, Any]) -> tuple[int, int, int, int]:
    """(input, cached, output, reasoning) from any provider's usage record."""
    def first(*keys: str) -> int:
        for k in keys:
            if isinstance(usage.get(k), (int, float)):
                return int(usage[k])
        return 0

    details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    out_details = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
    return (
        first("input_tokens", "prompt_tokens", "prompt_eval_count"),
        int(details.get("cached_tokens") or 0),
        first("output_tokens", "completion_tokens", "eval_count"),
        int(out_details.get("reasoning_tokens") or 0),
    )


def usd(usage: dict[str, Any], price: dict[str, float] | None) -> float | None:
    if price is None:
        return None
    i, c, o, _ = tokens(usage)
    return ((i - c) * price["input"] + c * price["cached_input"] + o * price["output"]) / 1e6


def price_of(provider: str, model: str, prices: dict[str, float] | None = None) -> dict[str, float] | None:
    """The prices to count with: given ones, else recorded ones, else zero for a free provider; None if unknown."""
    if prices is not None:
        return prices
    if provider in FREE_PROVIDERS:
        return {"input": 0.0, "cached_input": 0.0, "output": 0.0}
    return PRICES.get(model)


class CostCapReached(RuntimeError):
    """A call would go past the cost cap set for this run."""


def check_cap(provider: str, model: str, cap: float | None, prices: dict[str, float] | None = None) -> dict[str, float] | None:
    """The price to meter with; refuses a cap that cannot be metered (a model with no known price)."""
    price = price_of(provider, model, prices)
    if cap is not None and price is None:
        raise ValueError(f"there is no recorded price for {model}, so a cost cap cannot be kept; give its prices, or set no cap")
    return price


class CappedClient:
    """Wraps a client and refuses to send once ``cap`` USD has been spent (the request that crosses
    the cap is the last; overshoot is at most one reply). Counts every request either way."""

    def __init__(self, inner: LLMClient, price: dict[str, float] | None, cap: float | None, spent: float = 0.0):
        self.inner, self.price, self.cap, self.spent = inner, price, cap, spent
        self.provider, self.model = inner.provider, inner.model
        self.leaves_machine = getattr(inner, "leaves_machine", True)
        self.requests = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        if self.cap is not None and self.spent >= self.cap:
            raise CostCapReached(f"the cost cap of ${self.cap:.2f} is reached (${self.spent:.2f} spent)")
        response = self.inner.complete(request)
        self.requests += 1
        self.spent += usd(response.usage, self.price) or 0.0
        return response
