"""Structural checks on a TraceDataset, independent of domain.

These run after an adapter maps a bundle and again after any Gate 1 edit.
Errors mean the record is broken (dangling ids, pointers that do not resolve,
time values missing for the declared time model). Warnings mean the record is
valid but limits what can later be verified (e.g. a cycle in "before"
relations leaves no consistent order for a predictive cutoff).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from typing import Any

from traceforge.trace.model import (
    Episode,
    EventRole,
    Finding,
    Pointer,
    Severity,
    Source,
    TemporalRelation,
    TimeModel,
    TraceDataset,
)
from traceforge.trace.timeline import as_utc


def validate_dataset(dataset: TraceDataset) -> list[Finding]:
    findings: list[Finding] = []
    episode_ids = Counter(e.id for e in dataset.episodes)
    for eid, n in episode_ids.items():
        if n > 1:
            findings.append(_err("duplicate-episode-id", f"episode id {eid!r} used {n} times"))
    episodes = {e.id: e for e in dataset.episodes}
    for episode in dataset.episodes:
        findings.extend(_validate_episode(episode, dataset.sources, episodes))
    return findings


def _validate_episode(
    ep: Episode, sources: dict[str, Source], episodes: dict[str, Episode]
) -> Iterator[Finding]:
    def err(code: str, msg: str) -> Finding:
        return _err(code, msg, ep.id)

    def warn(code: str, msg: str) -> Finding:
        return Finding(severity=Severity.WARNING, code=code, message=msg, episode_id=ep.id)

    for sid in ep.source_ids:
        if sid not in sources:
            yield err("unknown-source", f"episode refers to missing source {sid!r}")

    kinds_of: dict[str, list[str]] = {}
    for kind, facts in (("entity", ep.entities), ("step", ep.steps), ("observation", ep.observations), ("event", ep.events), ("outcome", ep.outcomes)):
        for x in facts:
            kinds_of.setdefault(x.id, []).append(kind)
    for xid, kinds in kinds_of.items():
        if len(kinds) > 1:
            shared = " and ".join(sorted(set(kinds)))
            hint = ("; give one kind's ids a prefix (a reading plan's `id_prefix` on the event rule, and the same prefix on "
                    "relation rules that name those events)") if len(set(kinds)) > 1 else ""
            yield err("duplicate-id", f"id {xid!r} is used {len(kinds)} times in the episode, by {'each ' if len(set(kinds)) > 1 else ''}{shared}{hint}")

    entities = {x.id for x in ep.entities}
    steps = {x.id: x for x in ep.steps}
    events = {x.id: x for x in ep.events}

    def check_step(owner: str, step_id: str | None) -> Iterator[Finding]:
        if step_id is not None and step_id not in steps:
            yield err("unknown-step", f"{owner} refers to missing step {step_id!r}")

    for obs in ep.observations:
        if obs.entity_id not in entities:
            yield err("unknown-entity", f"observation {obs.id!r} refers to missing entity {obs.entity_id!r}")
        yield from check_step(f"observation {obs.id!r}", obs.step_id)
    for ev in ep.events:
        for ent in [*ev.entity_ids, *(p.entity_id for p in ev.parameters if p.entity_id)]:
            if ent not in entities:
                yield err("unknown-entity", f"event {ev.id!r} refers to missing entity {ent!r}")
        yield from check_step(f"event {ev.id!r}", ev.step_id)
        yield from check_step(f"event {ev.id!r}", ev.end_step_id)
        if ev.t_start is not None and ev.t_end is not None and ev.t_end < ev.t_start:
            yield err("event-ends-before-start", f"event {ev.id!r} ends at {ev.t_end} before it starts at {ev.t_start}")
    yield from check_step("declared cutoff", ep.declared_cutoff_step_id)
    for out in ep.outcomes:
        yield from check_step(f"outcome {out.id!r}", out.step_id)
    for rel in ep.relations:
        for end in (rel.source_id, rel.target_id):
            if end not in events:
                yield err("unknown-event", f"relation {rel.label!r} refers to missing event {end!r}")
        if rel.source_id == rel.target_id:
            yield warn("self-relation", f"event {rel.source_id!r} is related to itself ({rel.label})")

    yield from _check_time_model(ep, err, warn)
    yield from _check_variant(ep, episodes, err)

    facts: Iterable[Any] = [*ep.observations, *ep.events, *ep.relations, *ep.outcomes]
    for fact in facts:
        for ptr in [fact.origin, *fact.evidence]:
            if ptr is not None:
                problem = resolve_pointer(ptr, sources)
                if problem:
                    yield err("bad-pointer", problem)

    # An observation bound to a JSON field must carry exactly that field's value.
    for obs in ep.observations:
        for ptr in obs.evidence:
            if ptr.kind != "json_pointer" or resolve_pointer(ptr, sources):
                continue
            stored = json_pointer_get(sources[ptr.source_id].data, ptr.path)
            # isinstance check keeps True from matching 1 (Python treats them as equal)
            if stored != obs.value or isinstance(stored, bool) != isinstance(obs.value, bool):
                yield err(
                    "value-mismatch",
                    f"observation {obs.id!r} has value {obs.value!r} but {ptr.path} holds {stored!r}",
                )


def _check_time_model(ep: Episode, err, warn) -> Iterator[Finding]:
    ordered = sorted(ep.steps, key=lambda s: s.index)
    if ep.time_model is TimeModel.CONTINUOUS:
        if ep.steps and not ep.time_unit:
            yield err("missing-time-unit", "continuous time model needs time_unit")
        missing = [s.id for s in ordered if s.t is None]
        if missing:
            yield err("missing-time", f"continuous time model, but steps {missing[:5]} have no t")
        else:
            yield from _check_monotone(ordered, lambda s: s.t, err)
    elif ep.time_model is TimeModel.TIMESTAMPED:
        missing = [s.id for s in ordered if s.timestamp is None]
        if missing:
            yield err("missing-timestamp", f"timestamped time model, but steps {missing[:5]} have no timestamp (none was given, "
                      "or the one given could not be read as an ISO date-time)")
        else:
            yield from _check_monotone(ordered, lambda s: as_utc(s.timestamp), err)
    zoned = [s.timestamp.tzinfo is not None for s in ordered if s.timestamp is not None]
    if any(zoned) and not all(zoned):
        yield warn(
            "naive-and-zoned-times",
            f"{zoned.count(False)} of {len(zoned)} timestamps have no time zone while the others do; those without one "
            "are compared as UTC. If they are local times, the data should give their offset",
        )

    cycle = before_cycle(ep)
    if cycle:
        yield warn(
            "before-cycle",
            "'before' relations form a cycle (" + " -> ".join(cycle) + "); "
            "no single order exists for a predictive cutoff",
        )


def _check_monotone(ordered, key, err) -> Iterator[Finding]:
    for a, b in zip(ordered, ordered[1:]):
        if key(b) < key(a):
            yield err("time-not-monotone", f"step {b.id!r} is earlier than preceding step {a.id!r}")
            return


def before_cycle(ep: Episode) -> list[str] | None:
    graph: dict[str, set[str]] = {}
    for rel in ep.relations:
        if rel.relation is TemporalRelation.BEFORE and rel.source_id != rel.target_id:
            graph.setdefault(rel.source_id, set()).add(rel.target_id)
    state: dict[str, int] = {}  # 1 = on stack, 2 = done
    stack: list[str] = []

    def visit(node: str) -> list[str] | None:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if state.get(nxt) == 1:
                return stack[stack.index(nxt):] + [nxt]
            if nxt not in state:
                found = visit(nxt)
                if found:
                    return found
        stack.pop()
        state[node] = 2
        return None

    for node in sorted(graph):
        if node not in state:
            found = visit(node)
            if found:
                return found
    return None


def _check_variant(ep: Episode, episodes: dict[str, Episode], err) -> Iterator[Finding]:
    link = ep.variant_of
    if link is None:
        return
    base = episodes.get(link.of_episode_id)
    if base is None:
        yield err("unknown-variant-base", f"variant of missing episode {link.of_episode_id!r}")
        return
    match = [e for e in base.events if e.id == link.omitted_intervention_id]
    if not match or match[0].role is not EventRole.INTERVENTION:
        yield err(
            "bad-variant-intervention",
            f"{link.omitted_intervention_id!r} is not an intervention of episode {base.id!r}",
        )


def resolve_pointer(ptr: Pointer, sources: dict[str, Source]) -> str | None:
    """Return a problem description, or None if the pointer resolves."""
    src = sources.get(ptr.source_id)
    if src is None:
        return f"pointer into missing source {ptr.source_id!r}"
    if ptr.kind == "text_span":
        if src.text is None:
            return f"text span into source {src.id!r}, which has no text"
        if not 0 <= ptr.start < ptr.end <= len(src.text):
            return f"text span [{ptr.start}, {ptr.end}) outside source {src.id!r} (length {len(src.text)})"
        return None
    if ptr.kind == "json_pointer":
        try:
            json_pointer_get(src.data, ptr.path)
        except (KeyError, IndexError, ValueError) as exc:
            return f"json pointer {ptr.path!r} does not resolve in {src.id!r}: {exc}"
        return None
    rows = src.data if isinstance(src.data, list) else None
    if rows is None or not 0 <= ptr.row < len(rows):
        return f"table row {ptr.row} outside source {src.id!r}"
    if ptr.column is not None and ptr.column not in rows[ptr.row]:
        return f"table column {ptr.column!r} not in source {src.id!r}"
    return None


def json_pointer_get(doc: Any, path: str) -> Any:
    """Resolve an RFC 6901 JSON pointer."""
    if path == "":
        return doc
    if not path.startswith("/"):
        raise ValueError("JSON pointer must start with '/'")
    node = doc
    for raw in path[1:].split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list):
            if not token.isdigit():
                raise ValueError(f"list index expected, got {token!r}")
            node = node[int(token)]
        elif isinstance(node, dict):
            node = node[token]
        else:
            raise ValueError(f"cannot descend into {type(node).__name__} at {token!r}")
    return node


def _err(code: str, msg: str, episode_id: str | None = None) -> Finding:
    return Finding(severity=Severity.ERROR, code=code, message=msg, episode_id=episode_id)
