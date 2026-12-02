"""Distances between typed answers, and the test that two answers can never both be accepted.

Generalises SimPhysQA's ``scoring.distance`` and its clarification certificate:
two reference answers are disjoint when no single response can be accepted
for both, i.e. their acceptance regions do not meet. With radius
r = absolute + relative x |reference| (|reference| = 1 for rotations), the
triangle inequality makes ``distance > r1 + r2`` a sufficient certificate.
A difference larger than one tolerance is not enough.
"""

from __future__ import annotations

import math
from typing import Any

from traceforge.items.models import Tolerance


def default_metric(value: Any) -> str:
    if isinstance(value, (bool, str)) or (isinstance(value, list) and any(isinstance(v, str) for v in value)):
        return "exact"
    if isinstance(value, list):
        return "euclidean"
    return "absolute"


def _norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def magnitude(value: Any, metric: str) -> float:
    if metric == "rotation_angle":
        return 1.0
    return _norm(value) if isinstance(value, list) else abs(value)


def distance(a: Any, b: Any, metric: str) -> float | None:
    """Distance under ``metric``; None for exact comparison or values the metric cannot compare."""
    if metric == "exact":
        return None
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str):
        return None
    if metric == "absolute":
        return abs(a - b) if not isinstance(a, list) and not isinstance(b, list) else None
    if not (isinstance(a, list) and isinstance(b, list)) or len(a) != len(b) or not a:
        return None
    if metric == "euclidean":
        return _norm([x - y for x, y in zip(a, b)])
    if metric == "rotation_angle":  # unit quaternions, sign-invariant: q and -q are one rotation
        na, nb = _norm(a), _norm(b)
        if len(a) != 4 or na == 0 or nb == 0:
            return None
        dot = abs(sum(x * y for x, y in zip(a, b))) / (na * nb)
        return 2.0 * math.acos(min(1.0, dot))
    raise ValueError(f"unknown metric {metric!r}")


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, list) and isinstance(b, list) and all(isinstance(x, str) for x in a + b):
        return sorted(a) == sorted(b)  # sets
    return type(a) is type(b) and a == b if isinstance(a, bool) or isinstance(b, bool) else a == b


def disjoint(a: Any, b: Any, tolerance: Tolerance) -> tuple[bool, float | None, list[float] | None]:
    """(qualified, separation, radii): whether answers ``a`` and ``b`` have disjoint acceptance regions."""
    if tolerance.metric == "exact":
        return not _same(a, b), None, None
    d = distance(a, b, tolerance.metric)
    if d is None:
        return False, None, None
    radii = [tolerance.absolute + tolerance.relative * magnitude(v, tolerance.metric) for v in (a, b)]
    return d > sum(radii), d, radii
