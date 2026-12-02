"""Items as people and later stages see them: a text view, and full public / private records."""

from __future__ import annotations

from typing import Any

from traceforge.freeze.models import PublicView
from traceforge.items.models import Item, ItemSet
from traceforge.language.models import ComposedEpisode
from traceforge.trace.display import number


def public_record(item: Item, views: dict[str, PublicView], composed: dict[str, ComposedEpisode]) -> dict[str, Any]:
    """Everything a model answering the item may see: the question and each context episode's
    public view, public text and annotation. Nothing from the item's private part."""
    return {
        "item_id": item.item_id,
        "family": item.family.value,
        "split": item.split,
        **item.public.model_dump(mode="json", exclude={"context_episode_ids"}),
        "context": [
            {
                "episode_id": eid,
                "episode": views[eid].episode.model_dump(mode="json"),
                "texts": views[eid].texts,
                "annotation": composed[eid].model_dump(mode="json"),
            }
            for eid in item.public.context_episode_ids
        ],
    }


def private_record(item: Item) -> dict[str, Any]:
    """The reference, and what is private about how the item was made: its builder rule (which,
    for a clarification item, names the selector left out) and its quality notes."""
    return {
        "item_id": item.item_id,
        "family": item.family.value,
        "kind": item.kind,
        "private": item.private.model_dump(mode="json"),
        "quality": item.quality.model_dump(mode="json"),
    }


def _value(value) -> str:
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return "{" + ", ".join(value) + "}"
    return "-" if value is None else number(value)


def answer_format(item: Item) -> str:
    """How the answer must be given, in one line: its type, unit, tolerance and options."""
    spec = item.public.answer_spec
    answer = spec.answer_type + (f" in {spec.unit}" if spec.unit and spec.unit != "1" else "")
    if spec.tolerance and spec.tolerance_origin != "exact-readout":
        t = spec.tolerance
        answer += f", tolerance {t.metric} {number(t.absolute)} + {number(t.relative)}x ({spec.tolerance_origin})"
    elif spec.tolerance_origin:
        answer += f" ({spec.tolerance_origin})"
    if spec.options:
        answer += f", options: {', '.join(spec.options)}"
    return answer


def supplied_line(s) -> str:
    return f"supplied ({s.condition}): {s.entity} {s.quantity} = {_value(s.value)}{' ' + s.unit if s.unit and s.unit != '1' else ''}"


def render_item(item: Item, private: bool = False) -> str:
    p = item.public
    lines = [f"[{item.item_id}] {item.family.value}/{item.kind}  episode {item.episode_id} ({item.split})"]
    if len(p.context_episode_ids) > 1:
        lines.append(f"  context: {', '.join(p.context_episode_ids)}")
    lines.append(f"  Q: {p.question}")
    lines.append(f"  answer: {answer_format(item)}")
    for s in p.supplied:
        lines.append(f"  {supplied_line(s)}")
    for d in p.disclosed:
        lines.append(f"  discloses {d.fact}: {d.reason}")
    if p.clarification:
        lines.append(f"  instruction: {p.clarification.instruction}")
    q = item.quality
    status = q.family_status.value + (f"; weaker on {', '.join(q.weaknesses)}" if q.weaknesses else "")
    lines.append(f"  quality: {status}; answer evidence {q.answer_evidence}" + (f"; {q.derived_facts} derived facts" if q.derived_facts else ""))
    for note in [*q.caveats, *q.notes]:
        lines.append(f"    - {note}")
    if private:
        pr = item.private
        lines.append(f"  REFERENCE: {pr.answer_text}")
        if pr.withheld:
            lines.append(f"    withheld: {pr.withheld.selector}" + (f" (one of {', '.join(pr.withheld.options)})" if pr.withheld.options else ""))
        for c in pr.claims:
            lines.append(f"    {c.kind}: {c.text}")
        for i, c in enumerate(pr.completions):
            mark = "*" if i == pr.resolved else " "
            lines.append(f"   {mark}{completion_line(c)}")
        if pr.certificate:
            lines.append(f"    certificate: {pr.certificate.statement}")
    return "\n".join(lines)


def completion_line(c) -> str:
    return f"{c.value}: {_value(c.answer)}  (reply: {c.reply})"


def render_summary(items: ItemSet) -> str:
    lines = [f"{len(items.items)} items ({items.version}; annotation: {items.description_set or 'event language only'})"]
    for family, row in items.counts().items():
        lines.append(f"  {family:15} {row['items']:5} items from {row['episodes']} episodes, {row['skipped']} episodes without an item")
    reasons: dict[tuple[str, str], int] = {}
    for s in items.skipped:
        reasons[(s.family.value, s.reason)] = reasons.get((s.family.value, s.reason), 0) + 1
    for (family, reason), n in sorted(reasons.items(), key=lambda kv: -kv[1])[:8]:
        lines.append(f"    {family}: {n} x {reason}")
    return "\n".join(lines)
