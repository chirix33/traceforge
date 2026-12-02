"""Checks on a reading that no single reader can make: they compare it with the manifest.

* Declared answer tolerances (``Manifest.answer_tolerances``) must apply to some series, and their
  metric must be able to compare that series' values. A tolerance that matches nothing would
  silently leave answers compared exactly; a metric that cannot compare the values would leave
  answers that nothing can score.
* A reading must hold some fact a question can rest on. Free text alone holds none: TraceForge
  reads facts with plain code, never by asking a model to extract them, so a text corpus needs a
  table of labels (events, relations) that point into it.

Domain-agnostic: the checks look only at quantities, units and value shapes.
"""

from __future__ import annotations

import difflib

from traceforge.ingest.manifest import AnswerTolerance, Manifest
from traceforge.trace.model import Finding, Observation, Severity, TraceDataset


def _kind(value) -> str:
    if isinstance(value, bool):
        return "flag"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, list):
        return "vector"
    return "text"


def _applies(t: AnswerTolerance, o: Observation) -> bool:
    """The same rule the item builders use to pick a tolerance for a series."""
    return o.quantity == t.quantity and (t.entity is None or o.entity_id == t.entity) and not (t.unit and o.unit and o.unit != t.unit)


def _named(t: AnswerTolerance) -> str:
    return f"{t.quantity}" + (f" of {t.entity}" if t.entity else "") + (f" in {t.unit}" if t.unit else "")


def tolerance_findings(dataset: TraceDataset, manifest: Manifest) -> list[Finding]:
    observations = [o for e in dataset.episodes for o in e.observations]
    quantities = sorted({o.quantity for o in observations})
    out: list[Finding] = []
    for t in manifest.answer_tolerances:
        matched = [o for o in observations if _applies(t, o)]
        if not matched:
            same = [o for o in observations if o.quantity == t.quantity]
            if not same:
                close = difflib.get_close_matches(t.quantity, quantities, n=1)
                why = f"no series is named {t.quantity!r}" + (f" (did you mean {close[0]!r}?)" if close else "")
            elif t.entity and not any(o.entity_id == t.entity for o in same):
                why = f"no {t.quantity} series belongs to {t.entity!r}"
            else:
                units = sorted({o.unit for o in same if o.unit})
                why = f"the {t.quantity} series are in {', '.join(units)}, not {t.unit}"
            out.append(Finding(
                severity=Severity.WARNING, code="tolerance-unused",
                message=f"the manifest's answer tolerance for {_named(t)} applies to no series: {why}; answers about those "
                        "series are compared exactly. Correct the manifest's quantity, entity or unit",
            ))
            continue
        kinds = {_kind(o.value) for o in matched}
        wanted = "number" if t.metric == "absolute" else "vector"
        wrong = sorted(kinds - {wanted, "flag", "text"})
        if wrong:
            other = "euclidean (for vectors)" if t.metric == "absolute" else "absolute (for single numbers)"
            out.append(Finding(
                severity=Severity.ERROR, code="tolerance-metric",
                message=f"the manifest's answer tolerance for {_named(t)} uses the {t.metric} metric, which compares "
                        f"{'single numbers' if t.metric == 'absolute' else 'vectors'}, but its readings are {' and '.join(w + 's' for w in wrong)}, "
                        f"so no answer about them could be scored. Use {other}",
            ))
        elif wanted not in kinds:
            out.append(Finding(
                severity=Severity.WARNING, code="tolerance-unused",
                message=f"the manifest's answer tolerance for {_named(t)} applies only to text or flag readings, which are "
                        "compared exactly whatever the tolerance",
            ))
    return out


def fact_findings(dataset: TraceDataset) -> list[Finding]:
    eps = dataset.episodes
    if not eps or any(e.observations or e.events or e.relations or e.outcomes for e in eps):
        return []
    texts = any(src.text for src in dataset.sources.values())
    return [Finding(
        severity=Severity.ERROR, code="no-facts",
        message=f"the reading has {len(eps)} episodes but no observations, events, relations or outcomes, so no question "
                "can rest on it" + (
                    ". Text alone cannot be read: TraceForge reads facts with plain code, never by having a model extract "
                    "them, so the texts need a table of labels (the events and relations each one reports) that points into them"
                    if texts else ""),
    )]
