"""Helpers for editing the reading plan with forms: the dataset's real field paths, and a Check that
reads the data with an edited plan and records nothing.

Check uses the same core reader as the Gate 1 card and as saving a plan (``ingest`` with the run's
mapping edits), so what it reports is what "Read with this plan" then produces. It never calls
``Pipeline.edit_plan``: no version is stored and the run's history does not change.
"""

from __future__ import annotations

import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as Late
from typing import Any

from pydantic import ValidationError
from traceforge.ingest import IngestError, ingest, load_bundle
from traceforge.ingest.plan import ReadingPlan, edited_elements
from traceforge.ingest.plan_reader import dead_paths, summarize, unread_fields
from traceforge.ingest.profile import profile_bundle, uncovered_lists

from . import notes
from .jobs import UserFacing

FIELDS = 600      # field paths listed per table
FINDINGS = 12     # finding groups shown
SECONDS = 45      # a check that takes longer is stopped waiting for

_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="plan-check")
_lock = threading.Lock()
_fields: dict[str, dict[str, Any]] = {}


def fields(bundle_path: str, digest: str) -> dict[str, Any]:
    """Every field path of every table, as the core's profile sees them ('*' = each item of a list)."""
    with _lock:
        hit = _fields.get(digest)
    if hit is not None:
        return hit
    bundle = load_bundle(bundle_path)
    profile = profile_bundle(bundle)
    out = {"tables": {}, "documents": len(bundle.documents)}
    for t, tp in profile.tables.items():
        paths = [p for p in tp.fields if p != "/"]
        out["tables"][t] = {
            "rows": tp.rows,
            "fields": [{"path": p, "types": [k for k, _ in tp.fields[p].types.most_common(2)], "lists": bool(tp.fields[p].lengths)}
                       for p in paths[:FIELDS]],
            "more": max(0, len(paths) - FIELDS),
        }
    with _lock:
        if len(_fields) > 40:
            _fields.clear()
        _fields[digest] = out
    return out


def _grouped(findings) -> list[dict[str, Any]]:
    by: dict[tuple[str, str], list] = defaultdict(list)
    for f in findings:
        by[(f.severity.value, f.code)].append(f)
    order = {"error": 0, "warning": 1, "info": 2}
    rows = sorted(by.items(), key=lambda kv: (order.get(kv[0][0], 3), kv[0][1]))
    return [notes.view(s, c, len(fs), fs[0].message) for (s, c), fs in rows[:FINDINGS]]


def _reading(ds, findings) -> dict[str, Any]:
    sev = Counter(f.severity.value for f in findings)
    return {"episodes": len(ds.episodes), "counts": summarize(ds), "errors": sev.get("error", 0), "warnings": sev.get("warning", 0),
            "findings": _grouped(findings)}


def check(run, current_result, raw: Any) -> dict[str, Any]:
    """Read the data with ``raw`` (a plan as JSON) beside the current reading. Records nothing."""
    try:
        plan = ReadingPlan.model_validate(raw)
    except ValidationError as exc:
        return {"refused": [f"{'.'.join(map(str, e['loc'])) or 'the plan'}: {e['msg']}" for e in exc.errors()[:6]]}

    def read():
        result = ingest(run.bundle_path, run.mapping_edits, strict_edits=False, plan=plan)
        bundle = load_bundle(run.bundle_path)
        return result, dead_paths(bundle, plan), uncovered_lists(profile_bundle(bundle), plan), unread_fields(bundle, plan)

    try:
        result, dead, uncovered, unread = _pool.submit(read).result(timeout=SECONDS)
    except Late as exc:
        raise UserFacing(f"The check took longer than {SECONDS} seconds and was stopped waiting for. Try a plan that reads less.") from exc
    except IngestError as exc:  # a plan that cannot run: the core's own words
        return {"refused": [str(exc)[:1200]]}
    heads = Counter("/".join(p.split("/")[:3]) for p in unread)
    return {
        "refused": None,
        "same": plan.digest() == run.plan_digest,
        "changed": edited_elements(run.reading_plan, plan),
        "new": {**_reading(result.dataset, result.findings), "dead": dead[:10], "uncovered": [f"{k} ({v})" for k, v in list(uncovered.items())[:10]],
                "unread": [f"{h} ({n})" for h, n in heads.most_common(12)]},
        "current": _reading(current_result.dataset, current_result.findings),
    }
