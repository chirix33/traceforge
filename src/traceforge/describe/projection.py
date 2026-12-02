"""Public view -> the projection an LLM describes. Domain-agnostic.

Timed episodes: one unit per public step; its sentence must cite the step and
the focus readings at it. The focus is a few changing series: the run's
override, else the adapter's ``description_focus`` hint, else the numeric
series that change most within the public window.

Order-only episodes: one unit per group of co-occurring events, in time
order; its sentence must cite every event of the group. Public events with no
temporal relation go to the context.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import NamedTuple

from traceforge.describe.models import DescribeOptions, Focus, ProjectedFact, ProjectedUnit, Projection
from traceforge.freeze.boundary import relation_key
from traceforge.freeze.models import PublicView
from traceforge.trace.model import Episode, TimeModel
from traceforge.trace.timeline import NoConsistentOrder, event_order, step_positions, time_unit

MAX_STATIC_FACTS = 12


def build_projection(view: PublicView, vocabulary: dict[str, str], options: DescribeOptions) -> Projection:
    ep = view.episode
    facts: dict[str, ProjectedFact] = {}
    context = {k: str(v) for k, v in (ep.metadata.get("context") or {}).items() if isinstance(v, str) and v.strip()}
    entities = [{"id": e.id, "kind": e.kind, **({"name": e.name} if e.name else {})} for e in ep.entities]
    if ep.time_model is TimeModel.ORDINAL:
        focus, units, context_keys, summary = _ordinal_units(ep, vocabulary, facts)
    else:
        focus, units, context_keys, summary = _timed_units(ep, vocabulary, facts, options)
    return Projection(
        episode_id=ep.id,
        time_model=ep.time_model.value,
        time_unit=time_unit(ep),
        context=context,
        entities=entities,
        focus=focus,
        context_keys=context_keys,
        summary_required=summary,
        units=units,
        facts=facts,
    )


def projection_digest(projection: Projection) -> str:
    return hashlib.sha256(json.dumps(projection.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()


def _endpoints(units: list[ProjectedUnit]) -> list[str]:
    """The summary must cite the first and last units (once each, if they are the same)."""
    if not units:
        return []
    return list(dict.fromkeys([*units[0].required, *units[-1].required]))


# ---------------------------------------------------------------------------- timed


def choose_focus(ep: Episode, options: DescribeOptions) -> list[Focus]:
    series: dict[tuple[str, str], list] = defaultdict(list)
    for o in ep.observations:
        if o.step_id is not None and not isinstance(o.value, (bool, str)):
            series[(o.entity_id, o.quantity)].append(o.value)
    wanted = options.focus or [Focus(**f) for f in ep.metadata.get("description_focus") or []]
    chosen = [f for f in wanted if (f.entity, f.quantity) in series]
    if not chosen:
        def rank(item):
            (entity, quantity), values = item
            distinct = len({json.dumps(v) for v in values})
            return (-distinct, isinstance(values[0], list), entity, quantity)  # changing, scalar, then by name

        chosen = [Focus(entity=e, quantity=q) for (e, q), _ in sorted(series.items(), key=rank)]
    return chosen[: options.max_focus]


def _timed_units(ep: Episode, vocabulary, facts, options):
    positions = step_positions(ep)
    focus = choose_focus(ep, options)
    wanted = {(f.entity, f.quantity) for f in focus}
    focal_at: dict[str, list[str]] = defaultdict(list)
    for o in ep.observations:
        if o.step_id is not None and (o.entity_id, o.quantity) in wanted:
            key = f"observation:{o.id}"
            facts[key] = ProjectedFact(
                key=key,
                kind="observation",
                time=positions[o.step_id],
                entity=o.entity_id,
                quantity=o.quantity,
                value=o.value,
                unit=o.unit,
                frame=o.frame,
            )
            focal_at[o.step_id].append(key)

    context_keys = []
    focal_entities = {f.entity for f in focus}
    static = sorted((o for o in ep.observations if o.step_id is None and o.entity_id in focal_entities), key=lambda o: (o.entity_id, o.quantity))
    for o in static[:MAX_STATIC_FACTS]:
        key = f"observation:{o.id}"
        facts[key] = ProjectedFact(
            key=key, kind="observation", entity=o.entity_id, quantity=o.quantity, value=o.value, unit=o.unit, frame=o.frame
        )
        context_keys.append(key)
    for e in ep.events:  # scheduled controls/interventions, and realised events already over
        key = f"event:{e.id}"
        facts[key] = ProjectedFact(
            key=key,
            kind="event",
            event_type=e.type,
            name=vocabulary.get(e.type),
            role=e.role.value,
            scheduled=e.scheduled,
            start=e.t_start,
            end=e.t_end,
            entity=e.entity_ids[0] if len(e.entity_ids) == 1 else None,
        )
        context_keys.append(key)

    units = []
    for s in sorted(ep.steps, key=lambda s: positions[s.id]):
        step_key = f"step:{s.id}"
        facts[step_key] = ProjectedFact(key=step_key, kind="step", time=positions[s.id])
        keys = [step_key, *focal_at.get(s.id, [])]
        units.append(ProjectedUnit(unit_id=s.id, position=positions[s.id], keys=keys, required=keys))
    summary = _endpoints(units)
    return focus, units, context_keys, summary


# ---------------------------------------------------------------------------- order-only


class OrdinalLayout(NamedTuple):
    """How an order-only episode is cut into units; shared with the event language."""

    units: list[tuple[str, list[str]]]  # (unit id, its event ids), in time order when ordered
    unordered: list[str]  # events in no unit (no temporal relation), when ordered
    ordered: bool  # False: one unit per event, implying no sequence
    problem: str | None  # why there is no single order, when relations exist


def ordinal_layout(ep: Episode) -> OrdinalLayout:
    try:
        order, group, _ = event_order(ep)
        problem = None
    except NoConsistentOrder as exc:
        order, group, problem = [], {}, str(exc)
    if not order:
        # No single order (or no relations at all): one unit per event, in id order.
        units = [(f"event-{i + 1}", [eid]) for i, eid in enumerate(sorted(e.id for e in ep.events))]
        return OrdinalLayout(units, [], False, problem)
    members: dict[str, list[str]] = defaultdict(list)
    for eid, g in group.items():
        if g in order:
            members[g].append(eid)
    units = [(f"group-{i + 1}", sorted(members[g])) for i, g in enumerate(order)]
    placed = {e for _, ids in units for e in ids}
    return OrdinalLayout(units, sorted(e.id for e in ep.events if e.id not in placed), True, None)


def _ordinal_units(ep: Episode, vocabulary, facts):
    for e in ep.events:
        key = f"event:{e.id}"
        facts[key] = ProjectedFact(key=key, kind="event", event_type=e.type, name=vocabulary.get(e.type) or e.label, role=e.role.value)
    for r in ep.relations:
        key = f"relation:{relation_key(r)}"
        facts[key] = ProjectedFact(key=key, kind="relation", relation=r.relation.value, source=r.source_id, target=r.target_id)
    layout = ordinal_layout(ep)
    units = []
    if not layout.ordered:
        # A unit may cite the relations into its event and the events they come
        # from; order wording still needs a bound 'before' relation.
        for i, (unit_id, (eid,)) in enumerate(layout.units):
            into = [r for r in ep.relations if r.target_id == eid]
            sources = sorted({f"event:{r.source_id}" for r in into if r.source_id != eid})
            keys = [f"event:{eid}", *[f"relation:{relation_key(r)}" for r in into], *sources]
            units.append(ProjectedUnit(unit_id=unit_id, position=float(i + 1), keys=keys, required=[f"event:{eid}"]))
        return [], units, [], _endpoints(units)
    unit_of = {e: i for i, (_, ids) in enumerate(layout.units) for e in ids}
    for i, (unit_id, ids) in enumerate(layout.units):
        event_keys = [f"event:{e}" for e in ids]
        relation_keys = [
            f"relation:{relation_key(r)}"
            for r in ep.relations
            if unit_of.get(r.target_id) == i and r.source_id in unit_of and unit_of[r.source_id] <= i
        ]
        units.append(ProjectedUnit(unit_id=unit_id, position=float(i + 1), keys=event_keys + relation_keys, required=event_keys))
    context_keys = [f"event:{e}" for e in layout.unordered]
    return [], units, context_keys, _endpoints(units)
