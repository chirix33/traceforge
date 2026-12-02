"""Registry of domain adapters."""

from __future__ import annotations

from traceforge.adapters.base import Adapter
from traceforge.adapters.chronocti import ChronoCTIAdapter
from traceforge.adapters.h2sim import H2SimAdapter
from traceforge.adapters.simglucose import SimglucoseAdapter
from traceforge.adapters.simphysqa import SimPhysQAAdapter

_REGISTRY: dict[str, Adapter] = {a.name: a for a in [ChronoCTIAdapter(), SimPhysQAAdapter(), SimglucoseAdapter(), H2SimAdapter()]}


def get_adapter(name: str) -> Adapter:
    try:
        return _REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"unknown adapter {name!r} (known: {known})") from None


def adapter_names() -> list[str]:
    return sorted(_REGISTRY)


__all__ = ["Adapter", "adapter_names", "get_adapter"]
