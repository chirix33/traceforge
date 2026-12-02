"""What the data says about each field a reading plan skips, so its reason can be checked.

The plan's `ignored` reasons are the model's own words and nothing in the core checks them. This
counts, over every row, how often each skipped field holds a value, and which values it holds.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from traceforge.ingest.loader import LoadedBundle
from traceforge.ingest.plan import ReadingPlan
from traceforge.ingest.plan_reader import leaf_paths

MAX_ROWS = 200_000
# a reason that says the field never holds anything
CLAIMS_EMPTY = re.compile(
    r"\b(always|all|every|entirely|only)\b[^.;]*\b(empty|null|none|blank|missing|false|unset|zero)\b"
    r"|\b(empty|null|blank|unset)\b[^.;]*\b(always|every|all)\b"
    r"|\bnever\b[^.;]*\b(set|used|filled|populated|present|true)\b"
    r"|\b(unused|unpopulated|no values?)\b",
    re.I,
)


def _empty(v: Any) -> bool:
    return v is None or v == "" or v == [] or v == {} or (isinstance(v, str) and not v.strip())


def _shown(v: Any) -> str:
    text = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
    return text if len(text) <= 40 else text[:37] + "..."


def _where(bundle: LoadedBundle, plan: ReadingPlan, field: str) -> tuple[list[dict], str]:
    """The rows a skipped field lives in, and its path within them ('/a/b', with * for list items)."""
    head = re.match(r"([A-Za-z0-9_-]+)[:.](.+)$", field)  # "TABLE:/path" as the core writes it; models also write "TABLE.path"
    if head and head.group(1) in bundle.tables and head.group(1) not in (plan.records.table, *(j.table for j in plan.records.join)):
        rows, path = bundle.tables[head.group(1)], head.group(2)
    else:
        path = field
        rows = [r for t in (plan.records.table, *(j.table for j in plan.records.join)) for r in bundle.tables.get(t, [])]
    return rows[:MAX_ROWS], "/" + path.strip().strip("/")


def check(bundle: LoadedBundle, plan: ReadingPlan) -> dict[str, dict[str, Any]]:
    """For each field in the plan's `ignored`: rows, rows with a value, the commonest values, and
    whether its reason claims emptiness the data contradicts."""
    out: dict[str, dict[str, Any]] = {}
    for field, reason in plan.ignored.items():
        rows, path = _where(bundle, plan, field)
        filled, values = 0, Counter()
        for row in rows:
            leaves = [v for p, v in leaf_paths(row) if p == path or p.startswith(path + "/")]
            kept = [v for v in leaves if not _empty(v)]
            if kept:
                filled += 1
                values.update(_shown(v) for v in kept[:20])
        claims = bool(reason and CLAIMS_EMPTY.search(reason))
        # a reason claiming "always false" is contradicted by any true; one claiming "empty" by any value
        says_false = bool(reason and re.search(r"\bfalse\b", reason, re.I))
        contradicted = claims and (any(v not in ("false", "0") for v in values) if says_false else filled > 0)
        out[field] = {
            "rows": len(rows), "filled": filled, "values": [[v, n] for v, n in values.most_common(3)],
            "distinct": len(values), "contradicted": contradicted,
        }
    return out
