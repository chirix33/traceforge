"""Plain sentences for the reading's findings, one per reader code, for any dataset.

The core's plan reader counts some cases and reports each count once, as an info finding whose
message is only "N time(s)". The number in that message is the real count; the finding group's
own count is 1. Other findings already carry a sentence, which is kept.
"""

from __future__ import annotations

import re

_TIMES = re.compile(r"^(\d+) time\(s\)$")
_SAMPLED = re.compile(r"^read (\d+) of (\d+) episodes")
_ONE = {"entities": "entity", "steps": "time point", "observations": "reading", "events": "event", "relations": "relation", "outcomes": "outcome"}

# counted notes from traceforge.ingest.plan_reader: {n} is the count
COUNTED = {
    "entity-missing-field": "{n} items the entities rule looked at had an empty id or kind, so they gave no entity.",
    "step-missing-id": "{n} items had no time-point id, so they gave no time point.",
    "step-unreadable-timestamp": "{n} time points had a date-time that could not be read, so they have no timestamp.",
    "observation-missing-field": "{n} items had no reading (an empty entity, quantity or value), so the readings rule skipped them.",
    "observation-unsupported-value": "{n} readings held a value of a kind TraceForge cannot store, so they were skipped.",
    "event-missing-type": "{n} items had no event type, so the events rule skipped them.",
    "event-missing-id": "{n} items had no event id, so the events rule skipped them.",
    "event-unknown-role": "{n} events had a role other than occurrence, intervention or control, so they were read as occurrences.",
    "relation-missing-end": "{n} items lacked one end of a relation, so the relations rule skipped them.",
    "outcome-missing-field": "{n} items had no outcome name or value, so the outcomes rule skipped them.",
    "csv-number-cells": "{n} spreadsheet cells held numbers written as text, and were read as numbers.",
}


def counted(code: str, message: str) -> int | None:
    """The real count of a counted note, or None for a finding that is not one."""
    m = _TIMES.match(message.strip())
    return int(m.group(1)) if m else None


def sentence(code: str, message: str) -> str:
    """One plain sentence for a finding group."""
    n = counted(code, message)
    if n is not None:
        shown = f"{n:,}"
        if code in COUNTED:
            return COUNTED[code].format(n=shown)
        if code.startswith("merged-repeat-"):
            one = _ONE.get(code.removeprefix("merged-repeat-"), "fact")
            return f"{shown} {'time' if n == 1 else 'times'} the same {one} appeared again and was combined into one."
        return f"{code.replace('-', ' ').capitalize()}: {shown} {'time' if n == 1 else 'times'}."
    m = _SAMPLED.match(message)
    if code == "sampled" and m:
        return f"This read {int(m.group(1)):,} of {int(m.group(2)):,} episodes, a sample."
    return message


def view(severity: str, code: str, count: int, message: str) -> dict:
    """A finding group for the page: the real count, and its sentence."""
    n = counted(code, message)
    return {"severity": severity, "code": code, "count": n if n is not None else count, "message": message[:400],
            "text": sentence(code, message)[:400], "counted": n is not None}
