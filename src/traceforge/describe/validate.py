"""Deterministic checks on a generated description, chosen by time model, never by domain.

Generalises SimPhysQA's validator (simphysqa/annotation.py validate_generated):
exact unit identity and order, length limits, no causal or intent claims,
bindings that exist and include what is required, every number supported by
a bound value, the focus readings stated in full with their unit and frame,
direction words checked against the bound readings, and future wording only
for declared schedules. Order-only data adds: each event named, and order or
together wording backed by a bound relation of that kind.

Passing these checks constrains what the text asserts; it does not prove every
sentence is entailed by its bindings. That is what Gate 3 review is for.
"""

from __future__ import annotations

import math
import re

from pydantic import ValidationError

from traceforge.describe.models import DescriptionOutput, ProjectedFact, Projection

NUMBER = re.compile(r"(?<![A-Za-z0-9_.\-])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?(?![A-Za-z0-9_])")
CAUSAL = re.compile(
    r"\b(because|caus(e|es|ed|ing)|therefore|due to|goals?|intend(s|ed)?|intention|in order to|so that|"
    r"leads? to|led to|results? in|resulted in)\b",
    re.I,
)
FUTURE = re.compile(r"\b(will|future|eventually|forecast\w*|predict\w*|terminal|ends? up|outcome)\b", re.I)
DECLARED = re.compile(r"\b(scheduled|declared|planned)\b", re.I)
INCREASE = re.compile(r"\b(increas\w*|ris(e|es|ing)|rose|grow\w*|grew)\b", re.I)
DECREASE = re.compile(r"\b(decreas\w*|fall(s|ing)?|fell|drop\w*|declin\w*)\b", re.I)
ORDER_WORDS = re.compile(r"\b(after|before|follow\w*|then|next|preced\w*|subsequent\w*|later|earlier|prior)\b", re.I)
TOGETHER_WORDS = re.compile(
    r"\b(together|alongside|simultaneous\w*|concurrent\w*|overlap\w*|while|during|same time|at once)\b", re.I
)
UNITLESS = {None, "", "1"}
FRAMELESS = {None, "", "not_applicable"}


def parse_output(text: str) -> DescriptionOutput:
    return DescriptionOutput.model_validate_json(text)


def check(projection: Projection, text: str, summary_limit: int = 250, sentence_limit: int = 140) -> tuple[DescriptionOutput | None, list[str]]:
    """Return the parsed output and every problem found (empty when accepted)."""
    try:
        output = parse_output(text)
    except ValidationError as exc:
        first = exc.errors()[0]
        return None, [f"not valid against the response schema: {first['msg']} at {'/'.join(map(str, first['loc']))}"]
    problems: list[str] = []
    units = projection.units
    got = [u.unit_id for u in output.units]
    want = [u.unit_id for u in units]
    if got != want:
        problems.append(f"units must be exactly {want[:6]}{'...' if len(want) > 6 else ''} in order; got {got[:6]}")
        return output, problems

    all_keys = set(projection.facts)
    names = _names_with_digits(projection)
    problems += _sentence(projection, "summary", output.summary.text, output.summary.bindings, projection.summary_required, all_keys, summary_limit, names)
    for i, (unit, sentence) in enumerate(zip(units, output.units)):
        allowed = set(unit.keys) | set(projection.context_keys)
        if projection.time_model == "ordinal":
            allowed |= {k for earlier in units[:i] for k in earlier.keys}
        elif i > 0:
            allowed |= set(units[i - 1].keys)  # a change from the previous step may cite it
        problems += _sentence(projection, f"unit {unit.unit_id}", sentence.text, sentence.bindings, unit.required, allowed, sentence_limit, names)
    return output, problems


def _names_with_digits(projection: Projection) -> list[str]:
    """Names in the record that contain digits as well as letters (``adolescent#001``, ``pump-2``,
    ``T1566``), longest first. Their digits are part of a name, not a stated number, so the
    number check reads the text with them blanked out."""
    found: set[str] = set()
    for f in projection.facts.values():
        for v in (f.entity, f.quantity, f.unit, f.frame, f.event_type, f.name, f.role, f.relation, f.source, f.target):
            if isinstance(v, str) and any(c.isdigit() for c in v) and any(c.isalpha() for c in v):
                found.add(v)
    return sorted(found, key=lambda n: (-len(n), n))


def _without_names(text: str, names: list[str]) -> str:
    for name in names:
        if name in text:
            text = text.replace(name, " " * len(name))
    return text


def _sentence(
    projection: Projection, where: str, text: str, bindings: list[str], required: list[str], allowed: set[str], limit: int, names: list[str] = ()
) -> list[str]:
    facts = projection.facts
    out = []
    if not text.strip():
        return [f"{where}: empty"]
    if len(text) > limit:
        out.append(f"{where}: {len(text)} characters, limit {limit}")
    if m := CAUSAL.search(text):
        out.append(f"{where}: causal or intent claim {m.group()!r} is not allowed")
    if len(bindings) != len(set(bindings)):
        out.append(f"{where}: a binding is repeated")
    unknown = [b for b in bindings if b not in facts]
    if unknown:
        out.append(f"{where}: unknown binding {unknown[0]!r}")
        return out
    outside = [b for b in bindings if b not in allowed]
    if outside:
        out.append(f"{where}: binding {outside[0]!r} belongs to another unit")
    missing = [k for k in required if k not in bindings]
    if missing:
        out.append(f"{where}: must bind {missing[0]!r}")
    bound = [facts[b] for b in bindings]

    if FUTURE.search(text) and not (DECLARED.search(text) and any(f.kind == "event" and f.scheduled for f in bound)):
        out.append(f"{where}: describes the future; only a bound scheduled event may be mentioned, as scheduled or declared")

    supported = [n for f in bound for n in _numbers(f)]
    # text readings ("21,5", "n/a") are stated as written: like names, their digits are not numbers
    texts = sorted({v for f in bound for v in (f.value if isinstance(f.value, list) else [f.value]) if isinstance(v, str)}, key=lambda v: (-len(v), v))
    literals = [float(m.group()) for m in NUMBER.finditer(_without_names(text, [*names, *texts]))]
    for x in literals:
        if not any(_near(x, s) for s in supported):
            out.append(f"{where}: number {x:g} is not in any bound fact")
            break

    if projection.time_model == "ordinal":
        out += _ordinal_checks(where, text, bound, [facts[k] for k in required])
    else:
        out += _timed_checks(projection, where, text, bound, [facts[k] for k in required], literals)
    return out


def _timed_checks(projection, where, text, bound, required, literals) -> list[str]:
    out = []
    for f in required:
        if f.kind != "observation":
            continue
        if f.entity not in text or f.quantity not in text:
            out.append(f"{where}: name the focus series exactly as {f.entity} {f.quantity}")
            break
        if where != "summary":  # the summary binds the endpoints; each step states its reading in full
            components = f.value if isinstance(f.value, list) else [f.value]
            numeric = [c for c in components if isinstance(c, (int, float)) and not isinstance(c, bool)]
            texts = [c for c in components if isinstance(c, str)]  # a text reading ("n/a") is stated as written
            if any(not any(_near(float(c), x) for x in literals) for c in numeric) or any(c not in text for c in texts):
                out.append(f"{where}: state the full reading of {f.entity} {f.quantity} ({f.value})")
                break
            if f.unit not in UNITLESS and not re.search(r"(?<![\w/])" + re.escape(f.unit) + r"(?![\w/])", text):
                out.append(f"{where}: give the unit {f.unit!r}")
                break
            if f.frame not in FRAMELESS and f.frame not in text:
                out.append(f"{where}: give the frame {f.frame!r}")
                break
    up, down = INCREASE.search(text), DECREASE.search(text)
    if up or down:
        series: dict[tuple, list] = {}
        for f in bound:
            if f.kind == "observation" and f.time is not None and isinstance(f.value, (int, float)) and not isinstance(f.value, bool):
                series.setdefault((f.entity, f.quantity), []).append((f.time, f.value))
        trends = [sorted(v) for v in series.values() if len(v) >= 2]
        if not trends:
            out.append(f"{where}: a change is claimed without binding two readings of the same series")
        else:
            if up and not any(t[-1][1] > t[0][1] for t in trends):
                out.append(f"{where}: claims an increase the bound readings do not show")
            if down and not any(t[-1][1] < t[0][1] for t in trends):
                out.append(f"{where}: claims a decrease the bound readings do not show")
    return out


def _ordinal_checks(where, text, bound, required) -> list[str]:
    out = []
    lowered = text.casefold()
    for f in required:
        names = [n for n in (f.name, f.event_type) if n]
        if f.kind == "event" and not any(n.casefold() in lowered for n in names):
            out.append(f"{where}: name the event {names[0]!r}")
            break
    kinds = {f.relation for f in bound if f.kind == "relation"}
    if ORDER_WORDS.search(text) and "before" not in kinds:
        out.append(f"{where}: order wording needs a bound 'before' relation")
    if TOGETHER_WORDS.search(text) and not kinds & {"overlap", "concurrent"}:
        out.append(f"{where}: 'together' wording needs a bound overlap or concurrent relation")
    return out


def _numbers(f: ProjectedFact):
    for v in (f.time, f.start, f.end):
        if v is not None:
            yield float(v)
    values = f.value if isinstance(f.value, list) else [f.value]
    for v in values:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            yield float(v)


def _near(x: float, y: float) -> bool:
    return math.isclose(x, y, rel_tol=1.1e-5, abs_tol=1.1e-6)
