"""The public/private boundary of one episode: cutoff choice, fact partition, public view.

Rules, for every domain:

Timed episodes (continuous or timestamped), with a cutoff at position c:
  steps at or before c, and observations on them, are public; static
  observations (no step) are public; scheduled events and controls are public
  (they are declared in advance, not observed); a realised event is public only
  if it is over by c; outcomes are public only if tied to a step at or before c.

Order-only episodes, with a cut after k event groups: events joined by
  overlap/concurrent relations form one group and stay on the same side; the
  first k groups in time order are public; every other event is private,
  including events with no temporal relation at all (nothing says they came
  before the cut).

Both: a relation is public only if both its events are; entities are public;
raw sources are never part of the public view, and narrative text is shown
only up to the first private fact it mentions, or withheld when that cannot be
located.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from traceforge.freeze.models import Cutoff, CutoffRule, PublicView, TextPolicy
from traceforge.trace.model import Episode, Relation, Source, TimeModel
from traceforge.trace.timeline import (
    NoConsistentOrder,
    cut_points,
    declared_cutoff,
    event_end,
    event_order,
    step_positions,
)


class NoCutoff(ValueError):
    """No cutoff leaves both a public prefix and a future to hold back."""


def relation_key(rel: Relation) -> str:
    return f"{rel.source_id}->{rel.target_id}:{rel.relation.value}:{rel.label}"


def fact_index(ep: Episode) -> dict[str, Any]:
    """Every fact of an episode under a stable key."""
    out: dict[str, Any] = {}
    out.update((f"step:{s.id}", s) for s in ep.steps)
    out.update((f"observation:{o.id}", o) for o in ep.observations)
    out.update((f"event:{e.id}", e) for e in ep.events)
    out.update((f"relation:{relation_key(r)}", r) for r in ep.relations)
    out.update((f"outcome:{o.id}", o) for o in ep.outcomes)
    return out


def facts_digest(ep: Episode, keys: set[str] | list[str]) -> str:
    index = fact_index(ep)
    body = [[k, index[k].model_dump(mode="json")] for k in sorted(keys)]
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------- cutoffs


def choose_cutoff(ep: Episode, before: float | None = None) -> Cutoff:
    """Pick the cutoff for an episode that needs a held-back future.

    ``before``: the cutoff must lie strictly before this time (an omitted
    intervention's onset), so the observed window is identical in both runs."""
    if ep.time_model is TimeModel.ORDINAL:
        return _order_cutoff(ep)
    positions = step_positions(ep)
    ordered = sorted(ep.steps, key=lambda s: positions[s.id])
    declared = declared_cutoff(ep)
    if declared is not None and (before is None or declared < before):
        step = ep.declared_cutoff_step_id
        rule = CutoffRule.DECLARED
    else:
        usable = [s for s in ordered[:-1] if before is None or positions[s.id] < before]
        if not usable:
            raise NoCutoff("no step lies before the intervention with another after it")
        step = usable[min(len(usable) - 1, (len(ordered) - 1) // 2)].id
        rule = CutoffRule.MIDDLE_STEP
    if not any(positions[s.id] > positions[step] for s in ordered):
        raise NoCutoff("the cutoff would leave no future to hold back")
    return Cutoff(rule=rule, step_id=step, position=positions[step])


def _order_cutoff(ep: Episode) -> Cutoff:
    try:
        order, _, edges = event_order(ep)
    except NoConsistentOrder as exc:
        raise NoCutoff(str(exc)) from exc
    # Cut after k groups, with a 'before' link crossing the cut, as near the middle as possible.
    candidates = cut_points(order, edges)
    if not candidates:
        raise NoCutoff("no cut leaves a 'before' link from the public part into the future")
    k = min(candidates, key=lambda k: (abs(k - len(order) / 2), k))
    return Cutoff(rule=CutoffRule.ORDER, position=float(k))


# ---------------------------------------------------------------------------- partition


def partition(ep: Episode, cutoff: Cutoff) -> tuple[set[str], set[str]]:
    index = fact_index(ep)
    if cutoff.rule is CutoffRule.NONE:
        return set(index), set()
    public: set[str] = set()
    if ep.time_model is TimeModel.ORDINAL:
        order, group, _ = event_order(ep)
        visible = set(order[: int(cutoff.position)])
        public_events = {e.id for e in ep.events if group.get(e.id) in visible}
        public |= {f"event:{e}" for e in public_events}
        public |= {f"observation:{o.id}" for o in ep.observations if o.step_id is None}
    else:
        positions = step_positions(ep)
        c = cutoff.position
        public |= {f"step:{s.id}" for s in ep.steps if positions[s.id] <= c}
        public |= {f"observation:{o.id}" for o in ep.observations if o.step_id is None or positions[o.step_id] <= c}
        for e in ep.events:
            end = event_end(ep, e)
            if e.scheduled or (end is not None and end <= c):
                public.add(f"event:{e.id}")
        public |= {f"outcome:{o.id}" for o in ep.outcomes if o.step_id is not None and positions[o.step_id] <= c}
        public_events = {k.removeprefix("event:") for k in public if k.startswith("event:")}
    public |= {f"relation:{relation_key(r)}" for r in ep.relations if r.source_id in public_events and r.target_id in public_events}
    return public, set(index) - public


def text_policies(ep: Episode, sources: dict[str, Source], private: set[str]) -> list[TextPolicy]:
    index = fact_index(ep)
    policies = []
    for sid in ep.source_ids:
        src = sources.get(sid)
        if src is None or src.text is None:
            continue
        if not private:
            policies.append(TextPolicy(source_id=sid, shown="full", reason="nothing is held back"))
            continue
        spans = {k: [p for p in getattr(index[k], "evidence", []) if p.kind == "text_span" and p.source_id == sid] for k in private}
        starts, unlocated = [], 0
        for key in private:
            if spans[key]:
                starts.append(min(p.start for p in spans[key]))
            elif key.startswith("step:"):
                continue
            elif key.startswith("relation:") and _told_with_its_events(index[key], private, spans):
                continue
            else:
                unlocated += 1
        if unlocated:
            policies.append(
                TextPolicy(
                    source_id=sid,
                    shown="withheld",
                    reason=f"{unlocated} private facts have no span in this text, so it cannot be cut safely",
                )
            )
        else:
            cut = min(starts)
            policies.append(TextPolicy(source_id=sid, shown="truncated", cut_at=cut, reason="cut at the first private fact"))
    return policies


def _told_with_its_events(rel: Relation, private: set[str], spans: dict[str, list]) -> bool:
    """A held-back relation needs no span of its own when each held-back event it joins has one:
    the text is cut before the first place any of them is told, so it is cut before the relation."""
    ends = [f"event:{e}" for e in (rel.source_id, rel.target_id) if f"event:{e}" in private]
    return bool(ends) and all(spans.get(k) for k in ends)


def public_view(ep: Episode, public: set[str], policies: list[TextPolicy], sources: dict[str, Source]) -> PublicView:
    def keep(prefix: str, items, key=lambda x: x.id):
        return [x for x in items if f"{prefix}:{key(x)}" in public]

    view = ep.model_copy(
        update={
            "steps": keep("step", ep.steps),
            "observations": keep("observation", ep.observations),
            "events": keep("event", ep.events),
            "relations": keep("relation", ep.relations, relation_key),
            "outcomes": keep("outcome", ep.outcomes),
            "source_ids": [],  # raw sources may hold private truth
            "variant_of": None,
        },
        deep=True,
    )
    texts = {}
    for p in policies:
        text = sources[p.source_id].text
        if p.shown == "full":
            texts[p.source_id] = text
        elif p.shown == "truncated":
            texts[p.source_id] = text[: p.cut_at]
    return PublicView(episode=view, texts=texts)
