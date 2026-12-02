"""Where things sit in time, for any time model. Shared by the evidence check and the freeze."""

from __future__ import annotations

import heapq
from datetime import UTC, datetime

from traceforge.trace.model import Episode, Event, Step, TemporalRelation, TimeModel

# A timestamped episode (a log with clock times) is placed on a clock of seconds since
# its own first timestamp, so its times read as durations ("1.3 s") and an episode's
# times do not depend on the date it was recorded.
TIMESTAMP_UNIT = "s"


def as_utc(ts: datetime) -> datetime:
    """A date-time that can be compared with any other: one without a time zone is read as UTC
    (never as this computer's local time, so positions do not depend on where TraceForge runs)."""
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)


_aware = as_utc


def _origin(ep: Episode) -> datetime | None:
    """The first timestamp of a timestamped episode: time zero of its clock."""
    if ep.time_model is not TimeModel.TIMESTAMPED:
        return None
    stamps = [_aware(s.timestamp) for s in ep.steps if s.timestamp is not None]
    return min(stamps) if stamps else None


def step_positions(ep: Episode) -> dict[str, float]:
    """Sortable time position of each step: t, else timestamp (seconds since the episode's
    first timestamp for a timestamped episode, else epoch seconds), else storage index."""
    origin = _origin(ep)
    out = {}
    for s in ep.steps:
        if s.t is not None:
            out[s.id] = s.t
        elif s.timestamp is not None:
            out[s.id] = (_aware(s.timestamp) - origin).total_seconds() if origin is not None else _aware(s.timestamp).timestamp()
        else:
            out[s.id] = float(s.index)
    return out


def time_unit(ep: Episode) -> str | None:
    """The unit of an episode's times: the declared one, or seconds for a timestamped episode."""
    if ep.time_unit:
        return ep.time_unit
    return TIMESTAMP_UNIT if ep.time_model is TimeModel.TIMESTAMPED else None


def step_time(ep: Episode, step: Step) -> float | None:
    """A step's time on the episode's clock: t, or seconds since the first timestamp for a
    timestamped episode; None when the episode only knows the order of its steps."""
    if step.t is not None:
        return step.t
    if step.timestamp is not None and ep.time_model is TimeModel.TIMESTAMPED:
        return step_positions(ep)[step.id]
    return None


def declared_cutoff(ep: Episode) -> float | None:
    """Position of the source's declared cutoff step, or None."""
    if ep.declared_cutoff_step_id is None:
        return None
    return step_positions(ep).get(ep.declared_cutoff_step_id)


def horizon(ep: Episode) -> float | None:
    positions = step_positions(ep).values()
    return max(positions) if positions else None


def event_onset(ep: Episode, event: Event) -> float | None:
    if event.t_start is not None:
        return event.t_start
    return step_positions(ep).get(event.step_id) if event.step_id else None


def event_end(ep: Episode, event: Event) -> float | None:
    """When the event is over (its start, for instantaneous events)."""
    if event.t_end is not None:
        return event.t_end
    if event.end_step_id:
        return step_positions(ep).get(event.end_step_id)
    return event_onset(ep, event)


class NoConsistentOrder(ValueError):
    """The relations do not admit one time order of the events."""


def event_groups(ep: Episode) -> dict[str, str]:
    """event id -> group id, joining events tied by overlap/concurrent relations
    (they happen together, so they belong on the same side of any cutoff)."""
    parent = {e.id: e.id for e in ep.events}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in ep.relations:
        if r.relation in (TemporalRelation.OVERLAP, TemporalRelation.CONCURRENT) and r.source_id in parent and r.target_id in parent:
            a, b = find(r.source_id), find(r.target_id)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return {e: find(e) for e in parent}


def event_order(ep: Episode) -> tuple[list[str], dict[str, str], set[tuple[str, str]]]:
    """Event groups in time order (ties broken by id), the event->group map, and the
    'before' edges between groups. Events with no temporal relation are left out.
    Raises NoConsistentOrder if 'before' contradicts itself or an overlap."""
    group = event_groups(ep)
    related = {x for r in ep.relations if r.relation is not TemporalRelation.UNRELATED for x in (r.source_id, r.target_id)}
    nodes = sorted({group[e] for e in related if e in group})
    edges: set[tuple[str, str]] = set()
    for r in ep.relations:
        if r.relation is TemporalRelation.BEFORE and r.source_id in group and r.target_id in group:
            a, b = group[r.source_id], group[r.target_id]
            if a == b:
                raise NoConsistentOrder(f"{r.source_id} is both before and alongside {r.target_id}")
            edges.add((a, b))
    indegree = {n: 0 for n in nodes}
    successors: dict[str, list[str]] = {n: [] for n in nodes}
    for a, b in sorted(edges):
        indegree[b] += 1
        successors[a].append(b)
    ready = [n for n in nodes if indegree[n] == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        n = heapq.heappop(ready)
        order.append(n)
        for b in successors[n]:
            indegree[b] -= 1
            if indegree[b] == 0:
                heapq.heappush(ready, b)
    if len(order) != len(nodes):
        raise NoConsistentOrder("'before' relations, with overlapping events taken together, form a cycle")
    return order, group, edges


def cut_points(order: list[str], edges: set[tuple[str, str]]) -> list[int]:
    """Numbers of leading groups k after which a 'before' link crosses into the rest."""
    position = {g: i for i, g in enumerate(order)}
    return [k for k in range(1, len(order)) if any(position[a] < k <= position[b] for a, b in edges)]
