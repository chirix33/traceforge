"""Gate 1 mapping edits: a person's corrections to how their data was read.

Edits change the interpretation, never the data: which episodes to leave out,
what a relation label means, which role an event type plays, readable names,
and the time unit. They are declarative and domain-agnostic, applied to the
adapter's output by the core, so they work the same for every adapter.

Every edit must refer to something that exists in the mapped data; a reference
to nothing is almost always a typo and is refused (``strict``). When revised
data is resubmitted, earlier edits that no longer apply are dropped with a
warning instead (``strict=False``).
"""

from __future__ import annotations

import hashlib
import json

from pydantic import BaseModel, ConfigDict, Field

from traceforge.trace.model import EventRole, Finding, Severity, TemporalRelation, TimeModel, TraceDataset


class MappingEdits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exclude_episodes: dict[str, str] = Field(default_factory=dict)  # episode id -> reason
    relation_labels: dict[str, TemporalRelation] = Field(default_factory=dict)  # dataset label -> meaning
    event_roles: dict[str, EventRole] = Field(default_factory=dict)  # event type -> role
    vocabulary: dict[str, str] = Field(default_factory=dict)  # term -> readable name
    time_unit: str | None = None  # for episodes with continuous time

    def is_empty(self) -> bool:
        return self == MappingEdits()

    def digest(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()


class EditError(ValueError):
    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


def label_key(label: str) -> str:
    """Relation labels match regardless of case and surrounding spaces."""
    return label.strip().casefold()


def apply_edits(dataset: TraceDataset, edits: MappingEdits, strict: bool = True) -> tuple[list[Finding], MappingEdits]:
    """Apply ``edits`` to ``dataset`` in place. Returns findings describing what
    changed and the edits that were actually applied."""
    findings: list[Finding] = []
    problems: list[str] = []
    effective = edits.model_copy(deep=True)

    def reject(field: str, key: str, message: str) -> None:
        if strict:
            problems.append(message)
        else:
            findings.append(_f(Severity.WARNING, "edit-dropped", f"{message}; edit dropped"))
            value = getattr(effective, field)
            if isinstance(value, dict):
                value.pop(key, None)
            else:
                setattr(effective, field, None)

    episode_ids = {e.id for e in dataset.episodes}
    labels = {label_key(r.label) for e in dataset.episodes for r in e.relations}
    event_types = {ev.type for e in dataset.episodes for ev in e.events}
    terms = set(dataset.vocabulary) | event_types | {ent.kind for e in dataset.episodes for ent in e.entities}
    timed = [e for e in dataset.episodes if e.time_model is TimeModel.CONTINUOUS]

    for eid in edits.exclude_episodes:
        if eid not in episode_ids:
            reject("exclude_episodes", eid, f"cannot exclude episode {eid!r}: no such episode")
    for label in edits.relation_labels:
        if label_key(label) not in labels:
            reject("relation_labels", label, f"relation label {label!r} does not occur in the data")
    for etype in edits.event_roles:
        if etype not in event_types:
            reject("event_roles", etype, f"event type {etype!r} does not occur in the data")
    for term in edits.vocabulary:
        if term not in terms:
            reject("vocabulary", term, f"term {term!r} does not occur in the data")
    if edits.time_unit is not None and not timed:
        reject("time_unit", "", "a time unit applies only to episodes with continuous time, and there are none")
    if set(effective.exclude_episodes) >= episode_ids and episode_ids:
        problems.append("the edits would exclude every episode")
    if problems:
        raise EditError(problems)

    _exclude(dataset, effective, findings)
    _relabel(dataset, effective, findings)
    _reassign_roles(dataset, effective, findings)
    if effective.vocabulary:
        dataset.vocabulary.update(effective.vocabulary)
        findings.append(_f(Severity.INFO, "edit-vocabulary", f"{len(effective.vocabulary)} terms renamed"))
    if effective.time_unit is not None:
        for ep in dataset.episodes:
            if ep.time_model is TimeModel.CONTINUOUS:
                ep.time_unit = effective.time_unit
        findings.append(_f(Severity.INFO, "edit-time-unit", f"time unit set to {effective.time_unit!r}"))
    return findings, effective


def _exclude(dataset: TraceDataset, edits: MappingEdits, findings: list[Finding]) -> None:
    if not edits.exclude_episodes:
        return
    drop = set(edits.exclude_episodes)
    # An alternative run is meaningless without its base: it goes with it.
    for ep in dataset.episodes:
        if ep.variant_of and ep.variant_of.of_episode_id in drop and ep.id not in drop:
            drop.add(ep.id)
            findings.append(
                _f(Severity.INFO, "edit-exclude", f"alternative excluded with its base {ep.variant_of.of_episode_id!r}", ep.id)
            )
    for eid, reason in edits.exclude_episodes.items():
        findings.append(_f(Severity.INFO, "edit-exclude", f"excluded at Gate 1: {reason or 'no reason given'}", eid))
    dataset.episodes = [e for e in dataset.episodes if e.id not in drop]


def _relabel(dataset: TraceDataset, edits: MappingEdits, findings: list[Finding]) -> None:
    if not edits.relation_labels:
        return
    meaning = {label_key(k): v for k, v in edits.relation_labels.items()}
    # Count what the edit governs, not what this pass changed: an adapter may
    # already have read the labels through the edits (see Adapter.map).
    governed = 0
    for ep in dataset.episodes:
        seen = set()
        kept = []
        for rel in ep.relations:
            new = meaning.get(label_key(rel.label))
            if new is not None:
                rel.relation = new
                governed += 1
            key = (rel.source_id, rel.target_id, rel.relation)
            if key not in seen:  # two labels may now mean the same thing
                seen.add(key)
                kept.append(rel)
        ep.relations = kept
    shown = ", ".join(f"{k} -> {v.value}" for k, v in edits.relation_labels.items())
    findings.append(_f(Severity.INFO, "edit-relations", f"relation labels read as {shown}; {governed} relations carry these labels"))


def _reassign_roles(dataset: TraceDataset, edits: MappingEdits, findings: list[Finding]) -> None:
    if not edits.event_roles:
        return
    changed = 0
    for ep in dataset.episodes:
        for ev in ep.events:
            role = edits.event_roles.get(ev.type)
            if role is not None and role is not ev.role:
                ev.role = role
                changed += 1
    shown = ", ".join(f"{k} -> {v.value}" for k, v in edits.event_roles.items())
    findings.append(_f(Severity.INFO, "edit-event-roles", f"event roles set: {shown}; {changed} events changed"))


def _f(severity: Severity, code: str, message: str, episode_id: str | None = None) -> Finding:
    return Finding(severity=severity, code=code, message=message, episode_id=episode_id)
