"""Stage 6: build QA items for the families approved at Gate 2. Deterministic, domain-agnostic.

Generalises SimPhysQA's family builders (``direct.py``, ``counterfactual.py``,
``explanation.py``, ``clarification.py``) from four physics domains to any
canonical trace. No model is called; every reference answer is read from the
record, and the same freeze always yields the same items.

Per family, for each episode the freeze kept for it, candidates are tried in a
fixed order and the first ``max_per_episode`` become items. Which series a
question asks about is chosen from the public view only (the adapter's focus
hint, then the series that change most in the public window), never from the
answer, so selection cannot favour particular outcomes.

* Direct: a reading of the public record. Timed: the latest public reading of a
  series (SimPhysQA's observed readout); then relations between two events,
  realised event times, outcomes and static properties.
* Predictive: what lies after the frozen cutoff. Timed: a series at the latest
  held-back step. Order-only: the set of event types the source places next --
  unshown events stated to come after a shown one, with no other unshown event
  stated to come before them. A partial order gives a set, not a sequence.
* Counterfactual: a series in the declared matched alternative, at the latest
  time at or before the alternative's horizon and after the omitted
  intervention's onset. The question shows the original, observed record.
* Explanation: a supplied comparison. Controlled: the two matched runs' readings
  at one time after the omitted intervention's onset, disclosed on purpose --
  never a reading another item holds back as its answer (preferably of a series
  no other item about the episode asks about), so explanations are built after
  predictive and counterfactual items. Pattern: two
  episodes of the same split that record the same relation between the same
  event types; the reference says what they share and how they differ, never why.
* Clarification: one selector (entity, time, episode) is left out so that at
  least two completions fit everything visible yet no single answer can be
  accepted for both (``scoring.disjoint``). The model is told to ask first but
  not what is missing; which selector was withheld, the reference clarifying
  question and the recorded reply (supplying only the selector) are private.

Items name private facts publicly only as ``disclosed``; ``audit_item`` checks
every item against the frozen boundary and the seal before a set is returned.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import cached_property
from itertools import islice
from typing import Any

from traceforge.capability.contracts import Context, Family, episode_quality
from traceforge.capability.report import Status
from traceforge.freeze.boundary import fact_index, relation_key
from traceforge.freeze.freezer import pair_freeze
from traceforge.freeze.models import CutoffRule, FreezePlan, PairFreeze, PrivateSeal, PublicView
from traceforge.items.models import (
    ITEMS_VERSION,
    AnswerSpec,
    Certificate,
    ClarificationPrompt,
    Completion,
    Disclosure,
    FactRef,
    Item,
    ItemOptions,
    ItemQuality,
    ItemSet,
    PrivatePart,
    PublicPart,
    ReferenceClaim,
    Skip,
    Supplied,
    Tolerance,
    Withheld,
)
from traceforge.items.scoring import default_metric, disjoint, distance, magnitude
from traceforge.language.build import event_names
from traceforge.trace.display import number
from traceforge.trace.model import Episode, Event, Observation, Provenance, Relation, Step, TemporalRelation, TimeModel, TraceDataset
from traceforge.trace.timeline import event_onset, event_order, step_positions, step_time, time_unit


class ItemLeak(RuntimeError):
    """An item breaks the frozen public/private boundary; a bug, not bad data."""


class ItemsMismatch(ValueError):
    """Stored items differ from what the frozen run produces now."""


CATEGORY_OPTIONS = ["before", "after", "overlap", "concurrent", "unrelated"]
_CATEGORY_TEXT = {
    "before": "{a} occurs before {b}",
    "after": "{b} occurs before {a}",
    "overlap": "{a} overlaps with {b}",
    "concurrent": "{a} and {b} are concurrent",
    "unrelated": "{a} and {b} are annotated as having no temporal relation",
}
_PATTERN_TEXT = {
    TemporalRelation.BEFORE: "{a} occurs before {b}",
    TemporalRelation.OVERLAP: "{a} overlaps with {b}",
    TemporalRelation.CONCURRENT: "{a} and {b} are concurrent",
    TemporalRelation.UNRELATED: "{a} and {b} are annotated as having no temporal relation",
}
CLARIFY = "Do not answer yet: ask for the one piece of information the question leaves out."
ACCEPTABLE = (
    "Any single focused question that asks for the {selector}; exact wording is not required. "
    "A question that asks for more, or that states or guesses an answer, needs human review."
)
QUERY_TIME = "the question names the time it asks about"
SUPPLIED = "supplied on purpose for the comparison; this reading is not part of the observed record"
EXACT_RULE = "Read the named value from the public record; the reference is the recorded value."
UNDECLARED_NOTE = "the dataset declares no tolerance for this series, so only the exact recorded value matches the reference"


# ---------------------------------------------------------------------------- context


@dataclass
class _Env:
    dataset: TraceDataset
    plan: FreezePlan
    seal: PrivateSeal
    views: dict[str, PublicView]
    statuses: dict[Family, Status]
    _facts: dict[str, dict[str, Any]] = field(default_factory=dict)
    # what items built so far hold back as answers, so later items never show it
    answers: set[str] = field(default_factory=set)  # str(FactRef)
    asked: set[tuple[str, str, str]] = field(default_factory=set)  # (episode, entity, quantity) of answer readings

    @cached_property
    def ctx(self) -> Context:
        return Context(self.dataset)

    @cached_property
    def episodes(self) -> dict[str, Episode]:
        return {e.id: e for e in self.dataset.episodes}

    @cached_property
    def frozen(self):
        return {e.episode_id: e for e in self.plan.episodes}

    @cached_property
    def sealed(self) -> dict[str, set[str]]:
        return {s.episode_id: set(s.private_keys) for s in self.seal.episodes}

    @cached_property
    def public_keys(self) -> dict[str, set[str]]:
        return {eid: set(fact_index(v.episode)) for eid, v in self.views.items()}

    @cached_property
    def family_episodes(self) -> dict[Family, set[str]]:
        return {f.family: set(f.episode_ids) for f in self.plan.families}

    def facts(self, episode_id: str) -> dict[str, Any]:
        if episode_id not in self._facts:
            self._facts[episode_id] = fact_index(self.episodes[episode_id])
        return self._facts[episode_id]

    def fact(self, ref: FactRef) -> Any:
        return self.facts(ref.episode_id).get(ref.key)

    def names(self, episode_id: str) -> dict[str, str]:
        return event_names(self.views[episode_id].episode, self.dataset.vocabulary)

    def intervention(self, episode_id: str, event_id: str) -> str:
        """'the declared intervention push', or 'the declared scheduled intervention' when the name says what it is."""
        name = self.names(episode_id)[event_id]
        return f"the declared {name}" if name.lower().split(" (")[0].endswith("intervention") else f"the declared intervention {name}"

    def type_name(self, event_type: str) -> str:
        name = self.dataset.vocabulary.get(event_type)
        return f"{name} ({event_type})" if name and name != event_type else event_type

    def same_split(self, episode_id: str) -> list[str]:
        split = self.frozen[episode_id].split
        return sorted(e for e, fe in self.frozen.items() if e != episode_id and fe.split == split)

    def partial(self, *episode_ids: str) -> bool:
        """Whether any of these episodes is shown only up to a cutoff, so 'the source records' means 'in the part shown'."""
        return any(self.frozen[e].cutoff.rule is not CutoffRule.NONE for e in episode_ids)

    def hold(self, item: Item) -> None:
        """Remember what an item holds back as its answer."""
        for ref in held_answers(item, self.public_keys):
            self.answers.add(str(ref))
            fact = self.fact(ref)
            if isinstance(fact, Observation):
                self.asked.add((ref.episode_id, fact.entity_id, fact.quantity))


def _ref(episode_id: str, prefix: str, fact) -> FactRef:
    key = relation_key(fact) if prefix == "relation" else fact.id
    return FactRef(episode_id=episode_id, key=f"{prefix}:{key}")


# ---------------------------------------------------------------------------- record helpers


def _ambiguous(ep: Episode) -> set[tuple[str | None, str, str]]:
    """(step or None, entity, quantity) holding two different readings: a question about it could not
    say which one is meant, so it is never asked (Gate 1 shows these as ``duplicate-reading``)."""
    first: dict[tuple[str | None, str, str], object] = {}
    out: set[tuple[str | None, str, str]] = set()
    for o in ep.observations:
        k = (o.step_id, o.entity_id, o.quantity)
        v = (type(o.value).__name__, tuple(o.value) if isinstance(o.value, list) else o.value)
        if first.setdefault(k, v) != v:
            out.add(k)
    return out


def _readings(ep: Episode) -> dict[tuple[str, str, str], Observation]:
    """(step, entity, quantity) -> observation, for answerable (non-text, not model-guessed) readings."""
    out = {}
    unclear = _ambiguous(ep)
    for o in ep.observations:
        if o.step_id and o.provenance is not Provenance.PREDICTED and not isinstance(o.value, str):
            if (o.step_id, o.entity_id, o.quantity) not in unclear:
                out.setdefault((o.step_id, o.entity_id, o.quantity), o)
    return out


def _series_order(view: Episode) -> list[tuple[str, str]]:
    """Series a question may ask about, from the public view: the focus hint first,
    then by how much they change in the public window (scalars before vectors), then by name."""
    values: dict[tuple[str, str], list] = defaultdict(list)
    for (_, entity, quantity), o in _readings(view).items():
        values[(entity, quantity)].append(o.value)
    hinted = [(f.get("entity"), f.get("quantity")) for f in view.metadata.get("description_focus") or []]
    hinted = list(dict.fromkeys(k for k in hinted if k in values))
    rest = sorted(
        (k for k in values if k not in hinted),
        key=lambda k: (-len({json.dumps(v) for v in values[k]}), isinstance(values[k][0], list), k),
    )
    return hinted + rest


def _tolerance(ep: Episode, entity: str, quantity: str, value, unit: str | None = None) -> tuple[Tolerance, str]:
    """The source's scoring tolerance for a series, else exact comparison ('undeclared').

    A tolerance naming the entity comes before one for the quantity of every entity (a
    manifest's, which has no entity). One naming a unit applies only to a series in that unit."""
    hints = [h for h in ep.metadata.get("answer_tolerances") or [] if h.get("quantity") == quantity]
    hints = [h for h in hints if not (h.get("unit") and unit and h["unit"] != unit)]
    for wanted in (entity, None):
        for hint in hints:
            if hint.get("entity") == wanted:
                return Tolerance(metric=hint["metric"], absolute=hint.get("absolute", 0.0), relative=hint.get("relative", 0.0)), "source"
    return Tolerance(metric=default_metric(value)), "undeclared"


def _answer_type(value) -> str:
    if isinstance(value, bool):
        return "boolean"
    return "vector" if isinstance(value, list) else "number"


def _units(unit: str | None, frame: str | None) -> str:
    parts = [p for p in (unit if unit and unit != "1" else None, f"{frame} frame" if frame else None) if p]
    return f" ({', '.join(parts)})" if parts else ""


def _with_unit(value, unit: str | None) -> str:
    return number(value) + (f" {unit}" if unit and unit != "1" else "")


def _at(ep: Episode, position: float) -> str:
    unit = time_unit(ep)
    return number(position) + (f" {unit}" if unit else "")


def _step_text(ep: Episode, step: Step) -> str:
    t = step_time(ep, step)
    if t is not None:
        return _at(ep, t)
    if step.timestamp is not None:
        return step.timestamp.isoformat()
    return f"step {step.index}"


def _steps_latest_first(ep: Episode, keep: Callable[[Step], bool] = lambda s: True) -> list[Step]:
    pos = step_positions(ep)
    return sorted((s for s in ep.steps if keep(s)), key=lambda s: (-pos[s.id], s.id))


def _readout_spec(ep: Episode, o: Observation, tolerance: Tolerance, origin: str, rule: str) -> AnswerSpec:
    return AnswerSpec(
        answer_type=_answer_type(o.value), unit=o.unit, frame=o.frame, tolerance=tolerance, tolerance_origin=origin, rule=rule
    )


def _exact(ep: Episode, entity: str, quantity: str, value) -> Tolerance:
    """Zero tolerance, measured the way the source measures the series."""
    metric = _tolerance(ep, entity, quantity, value)[0].metric
    return Tolerance(metric=metric)


def _usable(fact) -> bool:
    return getattr(fact, "provenance", None) is not Provenance.PREDICTED


def _undeclared(origin: str | None, tolerance: Tolerance) -> bool:
    """No declared tolerance where one would matter: flags and sets are compared exactly by nature."""
    return origin == "undeclared" and tolerance.metric != "exact"


# ---------------------------------------------------------------------------- direct


def _direct(env: _Env, eid: str, why: list[str]) -> Iterator[Item]:
    view = env.views[eid].episode
    readings = _readings(view)
    steps = {s.id: s for s in view.steps}
    for entity, quantity in _series_order(view):
        step = next((s for s in _steps_latest_first(view) if (s.id, entity, quantity) in readings), None)
        o = readings[(step.id, entity, quantity)]
        question = f"At the observed time {_step_text(view, step)}, what is the {quantity} of {entity}{_units(o.unit, o.frame)}?"
        yield _item(
            env,
            Family.DIRECT,
            "observation-readout",
            eid,
            [f"observation:{o.id}"],
            PublicPart(
                question=question,
                context_episode_ids=[eid],
                answer_spec=_readout_spec(view, o, _exact(view, entity, quantity, o.value), "exact-readout", EXACT_RULE),
                bindings=[_ref(eid, "step", step), _ref(eid, "observation", o)],
            ),
            PrivatePart(
                answer=o.value,
                answer_text=f"The {quantity} of {entity} at {_step_text(view, step)} is {_with_unit(o.value, o.unit)}.",
                answer_facts=[_ref(eid, "observation", o)],
                derivation={"rule": "latest public reading of the series", "step_id": step.id, "series": [entity, quantity]},
            ),
        )
    yield from _relation_readouts(env, eid)
    realised = sorted((e for e in view.events if not e.scheduled and _usable(e)), key=lambda e: e.id)
    if realised:
        types = sorted({e.type for e in realised})
        shown = " Only the part of the episode shown counts." if env.frozen[eid].cutoff.rule is not CutoffRule.NONE else ""
        yield _item(
            env,
            Family.DIRECT,
            "event-set-readout",
            eid,
            types,
            PublicPart(
                question=f"Which event types does the source record in this episode?{shown} Give the set of event types.",
                context_episode_ids=[eid],
                answer_spec=AnswerSpec(
                    answer_type="set",
                    rule="The reference is the set of types of the recorded events (not merely scheduled, not model-predicted). Compared as sets.",
                ),
            ),
            PrivatePart(
                answer=types,
                answer_text="Recorded: " + ", ".join(env.type_name(t) for t in types) + ".",
                answer_facts=[_ref(eid, "event", e) for e in realised],
                derivation={"rule": "types of the recorded events in the public view"},
            ),
        )
    names = env.names(eid)
    for e in sorted(view.events, key=lambda e: e.id):
        start = e.t_start if e.t_start is not None else (step_time(view, steps[e.step_id]) if e.step_id in steps else None)
        if e.scheduled or start is None or not _usable(e) or view.time_model is TimeModel.ORDINAL:
            continue
        unit = time_unit(view)
        clock = f" (in {unit}{', counted from the first recorded time' if view.time_model is TimeModel.TIMESTAMPED else ''})" if unit else ""
        yield _item(
            env,
            Family.DIRECT,
            "event-time-readout",
            eid,
            [f"event:{e.id}"],
            PublicPart(
                question=f"At what time does the recorded {names[e.id]} start{clock}?",
                context_episode_ids=[eid],
                answer_spec=AnswerSpec(
                    answer_type="number", unit=unit, tolerance=Tolerance(metric="absolute"), tolerance_origin="exact-readout", rule=EXACT_RULE
                ),
                bindings=[_ref(eid, "event", e)],
            ),
            PrivatePart(
                answer=start,
                answer_text=f"The recorded {names[e.id]} starts at {_at(view, start)}.",
                answer_facts=[_ref(eid, "event", e)],
                derivation={"rule": "start time of a realised event"},
            ),
        )
    for o in sorted(view.outcomes, key=lambda o: o.id):
        if not _usable(o) or isinstance(o.value, str):
            continue
        yield _item(
            env,
            Family.DIRECT,
            "outcome-readout",
            eid,
            [f"outcome:{o.id}"],
            PublicPart(
                question=f"What is the recorded outcome {o.name}?",
                context_episode_ids=[eid],
                answer_spec=AnswerSpec(
                    answer_type=_answer_type(o.value), tolerance=Tolerance(metric=default_metric(o.value)), tolerance_origin="exact-readout", rule=EXACT_RULE
                ),
                bindings=[_ref(eid, "outcome", o)],
            ),
            PrivatePart(
                answer=o.value,
                answer_text=f"The recorded outcome {o.name} is {number(o.value)}.",
                answer_facts=[_ref(eid, "outcome", o)],
                derivation={"rule": "recorded outcome"},
            ),
        )
    unclear = _ambiguous(view)
    for o in sorted(view.observations, key=lambda o: o.id):
        if o.step_id is not None or not _usable(o) or isinstance(o.value, str) or (None, o.entity_id, o.quantity) in unclear:
            continue
        yield _item(
            env,
            Family.DIRECT,
            "property-readout",
            eid,
            [f"observation:{o.id}"],
            PublicPart(
                question=f"What is the {o.quantity} of {o.entity_id}{_units(o.unit, o.frame)}?",
                context_episode_ids=[eid],
                answer_spec=_readout_spec(view, o, _exact(view, o.entity_id, o.quantity, o.value), "exact-readout", EXACT_RULE),
                bindings=[_ref(eid, "observation", o)],
            ),
            PrivatePart(
                answer=o.value,
                answer_text=f"The {o.quantity} of {o.entity_id} is {_with_unit(o.value, o.unit)}.",
                answer_facts=[_ref(eid, "observation", o)],
                derivation={"rule": "static property"},
            ),
        )
    why.append("no public reading, relation, realised event time, outcome or property to read out")


def _category(r: Relation, first: str) -> str:
    if r.relation is TemporalRelation.BEFORE:
        return "before" if r.source_id == first else "after"
    return r.relation.value


def _relation_readouts(env: _Env, eid: str) -> Iterator[Item]:
    """One item per related pair of public events: the relation(s) the source gives, as categories."""
    view = env.views[eid].episode
    names = env.names(eid)
    pairs: dict[frozenset, list[Relation]] = defaultdict(list)
    for r in view.relations:
        if r.source_id != r.target_id and _usable(r):
            pairs[frozenset((r.source_id, r.target_id))].append(r)

    def rank(rels: list[Relation]):
        rels = sorted(rels, key=relation_key)
        a = rels[0].source_id
        kinds = {_category(r, a) for r in rels}
        return (len(kinds) > 1, any(not r.evidence for r in rels), any(r.provenance is not Provenance.GOLD for r in rels), relation_key(rels[0]))

    for rels in sorted(pairs.values(), key=rank):
        rels = sorted(rels, key=relation_key)
        a, b = rels[0].source_id, rels[0].target_id
        cats = sorted({_category(r, a) for r in rels}, key=CATEGORY_OPTIONS.index)
        na, nb = names[a], names[b]
        labels = ", ".join(sorted({r.label for r in rels}))
        text = "; ".join(_CATEGORY_TEXT[c].format(a=na, b=nb) for c in cats)
        yield _item(
            env,
            Family.DIRECT,
            "relation-readout",
            eid,
            [a, b],
            PublicPart(
                question=f"According to the source, how is {na} related in time to {nb}?",
                context_episode_ids=[eid],
                answer_spec=AnswerSpec(
                    answer_type="category" if len(cats) == 1 else "set",
                    options=CATEGORY_OPTIONS,
                    rule=(
                        "Choose from the options, read from the first event to the second: before (the first occurs before "
                        "the second), after (the second occurs before the first), overlap, concurrent, unrelated (annotated "
                        "as having no relation). The reference is every relation the source gives for the pair."
                    ),
                ),
                bindings=[FactRef(episode_id=eid, key=f"event:{a}"), FactRef(episode_id=eid, key=f"event:{b}")],
            ),
            PrivatePart(
                answer=cats[0] if len(cats) == 1 else cats,
                answer_text=f"The source gives: {text} (source label: {labels}).",
                answer_facts=[_ref(eid, "relation", r) for r in rels],
                derivation={"rule": "relations the source gives for one pair of public events", "conflicting": len(cats) > 1},
            ),
        )


# ---------------------------------------------------------------------------- predictive


def _predictive(env: _Env, eid: str, why: list[str]) -> Iterator[Item]:
    fe = env.frozen[eid]
    if fe.cutoff.rule is CutoffRule.NONE:
        why.append("the episode has no cutoff")
        return
    if env.episodes[eid].time_model is TimeModel.ORDINAL:
        yield from _next_events(env, eid, why)
        return
    if env.episodes[eid].time_model is TimeModel.TIMESTAMPED:
        yield from _next_events_timed(env, eid, why)  # an event log is about its events: ask what begins next first
    full, view = env.episodes[eid], env.views[eid].episode
    sealed = env.sealed[eid]
    readings = _readings(full)
    cut = next(s for s in full.steps if s.id == fe.cutoff.step_id)
    later = _steps_latest_first(full, lambda s: f"step:{s.id}" in sealed)
    for entity, quantity in _series_order(view):
        found = next(((s, readings[(s.id, entity, quantity)]) for s in later if (s.id, entity, quantity) in readings), None)
        if found is None:
            continue
        step, o = found
        tolerance, origin = _tolerance(full, entity, quantity, o.value, o.unit)
        yield _item(
            env,
            Family.PREDICTIVE,
            "future-readout",
            eid,
            [f"observation:{o.id}"],
            PublicPart(
                question=(
                    f"The record is observed up to {_step_text(full, cut)}. "
                    f"What will the {quantity} of {entity} be at {_step_text(full, step)}{_units(o.unit, o.frame)}?"
                ),
                context_episode_ids=[eid],
                answer_spec=_readout_spec(
                    full, o, tolerance, origin,
                    "Predict the reading at the named time; the reference is the recorded value, held back at the freeze.",
                ),
                bindings=[_ref(eid, "step", cut)],
                disclosed=[Disclosure(fact=_ref(eid, "step", step), reason=QUERY_TIME)],
            ),
            PrivatePart(
                answer=o.value,
                answer_text=f"The {quantity} of {entity} at {_step_text(full, step)} is {_with_unit(o.value, o.unit)}.",
                answer_facts=[_ref(eid, "observation", o)],
                derivation={"rule": "latest held-back reading of the series", "cutoff_step_id": cut.id, "step_id": step.id, "series": [entity, quantity]},
            ),
            notes=[UNDECLARED_NOTE] if _undeclared(origin, tolerance) else [],
        )
    for o in sorted(full.outcomes, key=lambda o: o.id):
        if f"outcome:{o.id}" not in sealed or not _usable(o) or isinstance(o.value, str):
            continue
        tolerance = Tolerance(metric=default_metric(o.value))
        yield _item(
            env,
            Family.PREDICTIVE,
            "future-outcome",
            eid,
            [f"outcome:{o.id}"],
            PublicPart(
                question=f"The record is observed up to {_step_text(full, cut)}. What will the recorded outcome {o.name} be?",
                context_episode_ids=[eid],
                answer_spec=AnswerSpec(
                    answer_type=_answer_type(o.value), tolerance=tolerance, tolerance_origin="undeclared",
                    rule="Predict the outcome; the reference is the recorded value, held back at the freeze.",
                ),
                bindings=[_ref(eid, "step", cut)],
            ),
            PrivatePart(
                answer=o.value,
                answer_text=f"The recorded outcome {o.name} is {number(o.value)}.",
                answer_facts=[_ref(eid, "outcome", o)],
                derivation={"rule": "held-back outcome", "cutoff_step_id": cut.id},
            ),
            notes=[UNDECLARED_NOTE] if _undeclared("undeclared", tolerance) else [],
        )
    why.append("no held-back reading of a series that is public before the cutoff, and no held-back outcome")


def _next_events(env: _Env, eid: str, why: list[str]) -> Iterator[Item]:
    """Order-only episodes: the unshown events the source places next. The question states the
    shown events and the rule in steps; the reference spells out which events are held back and,
    for each one, why it is or is not next, so a reviewer can check it (Dr. Rahman's review of
    2026-11-23: the "before" relations alone did not show which events lie past the cut)."""
    full, view = env.episodes[eid], env.views[eid].episode
    order, group, _ = event_order(full)
    k = int(env.frozen[eid].cutoff.position)
    shown, unshown = set(order[:k]), set(order[k:])
    stated = [r for r in full.relations if r.relation is TemporalRelation.BEFORE and _usable(r) and r.source_id in group and r.target_id in group]
    before_unshown = [r for r in stated if group[r.source_id] in unshown and group[r.target_id] in unshown]
    preceded = {group[r.target_id] for r in before_unshown}  # the source states some unshown group comes first
    crossing = [r for r in stated if group[r.source_id] in shown and group[r.target_id] in unshown]
    nxt = {group[r.target_id] for r in crossing} - preceded
    if not nxt:
        why.append("no unshown event is stated to come after a shown one without another unshown event stated before it")
        return
    events = sorted((e for e in full.events if group.get(e.id) in nxt), key=lambda e: e.id)
    if not all(_usable(e) for e in events):
        why.append("an event that would be in the answer is a model prediction")
        return
    unlinked = {g for g in unshown - preceded - nxt}
    types = sorted({e.type for e in events})
    by_id = {e.id: e for e in full.events}
    position = {g: n for n, g in enumerate(order)}

    def names(ids) -> str:
        return ", ".join(dict.fromkeys(env.type_name(by_id[i].type) for i in sorted(ids, key=lambda i: (position.get(group.get(i), -1), i))))

    def members(groups) -> list[str]:
        return [e.id for e in full.events if group.get(e.id) in groups]

    def several(ids) -> bool:
        return len({by_id[i].type for i in ids}) > 1

    # the question names what the model sees: the events of the public view, in time order
    shown_ids = [e.id for e in view.events]
    # why each unshown group is, or is not, next
    after_shown = {g: sorted({r.source_id for r in crossing if group[r.target_id] == g}) for g in unshown}
    after_unshown = {g: sorted({r.source_id for r in before_unshown if group[r.target_id] == g}) for g in unshown}
    blocked = sorted((g for g in preceded if after_shown[g]), key=position.get)  # stated after a shown event, but not first
    later = sorted((g for g in preceded if not after_shown[g]), key=position.get)
    lines = [
        "Answer: " + ", ".join(env.type_name(t) for t in types) + ".",
        "Shown before the cut: " + names(shown_ids) + ".",
        "Held back after the cut: " + names(members(unshown)) + ".",
        *(
            f"Next: {names(members({g}))}, stated to come after {names(after_shown[g])} (shown); no held-back event is stated before it."
            for g in sorted(nxt, key=position.get)
        ),
        *(
            f"Not next: {names(members({g}))}. {'They are' if several(members({g})) else 'It is'} stated to come after "
            f"{names(after_shown[g])} (shown), but also after {names(after_unshown[g])} (held back)."
            for g in blocked
        ),
        *(f"Not next: {names(members({g}))}, stated to come after {names(after_unshown[g])} (held back)." for g in later),
        *(
            [
                f"Not next: {names(members(unlinked))}; the source states no order between "
                f"{'them' if several(members(unlinked)) else 'it'} and the shown events."
            ]
            if unlinked
            else []
        ),
    ]
    notes = [f"{len(unlinked)} unshown event groups have no stated order relative to the shown events and are not in the answer"] if unlinked else []
    reasons = [r for r in before_unshown if group[r.target_id] in blocked]  # what keeps a linked event out of the answer
    yield _item(
        env,
        Family.PREDICTIVE,
        "next-events",
        eid,
        types,
        PublicPart(
            question=(
                f"The episode is shown up to a cut in its time order. The events shown before the cut are: {names(shown_ids)}. "
                "The source also records events after the cut, which are not shown. Which of them come next? "
                "Count an event after the cut as next when (1) the source states it comes after at least one shown event, and "
                "(2) the source states no other event after the cut comes before it. Events stated to overlap or happen together "
                "count together. Give the set of event types."
            ),
            context_episode_ids=[eid],
            answer_spec=AnswerSpec(
                answer_type="set",
                rule=(
                    "The reference is the set of event types of the unshown events that the source states come after a shown event "
                    "and that no other unshown event is stated to precede; events that overlap or are concurrent count together. "
                    "Compared as sets."
                ),
            ),
        ),
        PrivatePart(
            answer=types,
            answer_text=" ".join(lines),
            answer_facts=[
                *(_ref(eid, "event", e) for e in events),
                *(_ref(eid, "relation", r) for r in sorted(crossing, key=relation_key) if group[r.target_id] in nxt),
                *(_ref(eid, "relation", r) for r in sorted(reasons, key=relation_key)),
            ],
            derivation={
                "rule": "minimal unshown event groups linked from the shown part",
                "cut_after_groups": k,
                "groups": len(order),
                "shown": shown_ids,
                "held_back": members(unshown),
                "next": members(nxt),
                "linked_but_after_held_back": members(set(blocked)),
                "after_held_back_only": members(set(later)),
                "unlinked": members(unlinked),
                "unlinked_groups": len(unlinked),
            },
        ),
        notes=notes,
    )


def _next_events_timed(env: _Env, eid: str, why: list[str]) -> Iterator[Item]:
    """Timestamped event logs: the event types whose held-back events begin first after the cutoff.
    Unlike the ordinal rule, the order comes from the recorded times, so it needs no 'before' relations."""
    full, fe, sealed = env.episodes[eid], env.frozen[eid], env.sealed[eid]
    cut = next(s for s in full.steps if s.id == fe.cutoff.step_id)
    c = fe.cutoff.position
    held = [(event_onset(full, e), e) for e in full.events if not e.scheduled and f"event:{e.id}" in sealed]
    later = [(t, e) for t, e in held if t is not None and t > c]
    if not later:
        why.append("no held-back event begins after the cutoff")
        return
    first = min(t for t, _ in later)
    events = sorted((e for t, e in later if t == first), key=lambda e: e.id)
    if not all(_usable(e) for e in events):
        why.append("an event that would be in the answer is a model prediction")
        return
    running = [e for t, e in held if t is not None and t <= c]  # began before the cutoff, still going on
    types = sorted({e.type for e in events})
    yield _item(
        env,
        Family.PREDICTIVE,
        "next-events-timed",
        eid,
        types,
        PublicPart(
            question=(
                f"The record is observed up to {_step_text(full, cut)}. "
                "Which event type or types begin next after that time? Give the set of event types."
            ),
            context_episode_ids=[eid],
            answer_spec=AnswerSpec(
                answer_type="set",
                rule=(
                    "The reference is the set of event types of the held-back events with the earliest recorded start after the cutoff; "
                    "events that start at the same time count together, and events already under way at the cutoff are not in the answer. "
                    "Compared as sets."
                ),
            ),
            bindings=[_ref(eid, "step", cut)],
        ),
        PrivatePart(
            answer=types,
            answer_text="Next: " + ", ".join(env.type_name(t) for t in types) + f", beginning at {_at(full, first)}.",
            answer_facts=[_ref(eid, "event", e) for e in events],
            derivation={"rule": "held-back events with the earliest start after the cutoff", "cutoff_step_id": cut.id,
                        "start": first, "under_way_at_cutoff": len(running)},
        ),
        notes=[f"{len(running)} events under way at the cutoff are not in the answer"] if running else [],
    )


# ---------------------------------------------------------------------------- counterfactual


def _counterfactual(env: _Env, eid: str, why: list[str]) -> Iterator[Item]:
    family = next(f for f in env.plan.families if f.family is Family.COUNTERFACTUAL)
    pairs = sorted((p for p in family.pairs if p.base_id == eid), key=lambda p: p.alternative_id)
    full, view = env.episodes[eid], env.views[eid].episode
    cut = next(s for s in full.steps if s.id == env.frozen[eid].cutoff.step_id)
    names = env.names(eid)
    for p in pairs:
        target = _matched_target(env, eid, p, need_base=False)
        if target is None:
            continue
        entity, quantity, t, alt_obs, _ = target
        if p.omitted_intervention_id not in names:
            why.append(f"the omitted intervention {p.omitted_intervention_id} is not public")
            continue
        tolerance, origin = _tolerance(full, entity, quantity, alt_obs.value, alt_obs.unit)
        base_step = _step_at(full, t)
        disclosed = [Disclosure(fact=_ref(eid, "step", base_step), reason=QUERY_TIME)] if base_step else []
        iname = env.intervention(eid, p.omitted_intervention_id)
        yield _item(
            env,
            Family.COUNTERFACTUAL,
            "omission-readout",
            eid,
            [p.alternative_id, f"observation:{alt_obs.id}"],
            PublicPart(
                question=(
                    f"The record is observed up to {_step_text(full, cut)}. If {iname} (starting at {_at(full, p.onset)}) "
                    f"were omitted, with every other condition and setting unchanged, what would the {quantity} of {entity} be "
                    f"at {_at(full, t)}{_units(alt_obs.unit, alt_obs.frame)}?"
                ),
                context_episode_ids=[eid],
                answer_spec=_readout_spec(
                    full, alt_obs, tolerance, origin,
                    "The reference is the reading of the declared matched run that omits the intervention, at the named time.",
                ),
                bindings=[FactRef(episode_id=eid, key=f"event:{p.omitted_intervention_id}"), _ref(eid, "step", cut)],
                disclosed=disclosed,
            ),
            PrivatePart(
                answer=alt_obs.value,
                answer_text=f"With {iname} omitted, the {quantity} of {entity} at {_at(full, t)} is {_with_unit(alt_obs.value, alt_obs.unit)}.",
                answer_facts=[_ref(p.alternative_id, "observation", alt_obs)],
                derivation={
                    "rule": "latest reading of the alternative after the onset and within the shared horizon",
                    "alternative_id": p.alternative_id,
                    "omitted_intervention_id": p.omitted_intervention_id,
                    "onset": p.onset,
                    "latest_target": p.latest_target,
                    "series": [entity, quantity],
                },
            ),
            notes=[UNDECLARED_NOTE] if _undeclared(origin, tolerance) else [],
        )
    if not pairs:
        why.append("no matched alternative is frozen for this episode")
    else:
        why.append("no public series has a reading in the alternative after the intervention starts and within the shared horizon")


def _step_at(ep: Episode, t: float) -> Step | None:
    pos = step_positions(ep)
    return next((s for s in sorted(ep.steps, key=lambda s: s.id) if pos[s.id] == t), None)


def _matched_target(env: _Env, eid: str, p: PairFreeze, need_base: bool, avoid: bool = False):
    """(entity, quantity, time, alternative reading, base reading or None) for the first public series
    the alternative records after the onset and within the shared horizon, at the latest such time.

    ``avoid``: skip readings other items hold back as answers, and try first the series no other
    item about these runs asks about (a nearby reading of an asked series still hints at its answer)."""
    full, view, alt = env.episodes[eid], env.views[eid].episode, env.episodes[p.alternative_id]
    alt_pos = step_positions(alt)
    alt_readings, base_readings = _readings(alt), _readings(full)
    window = _steps_latest_first(alt, lambda s: p.onset < alt_pos[s.id] <= p.latest_target)
    for spare in (True, False) if avoid else (False,):
        for entity, quantity in _series_order(view):
            if spare and {(eid, entity, quantity), (p.alternative_id, entity, quantity)} & env.asked:
                continue
            for s in window:
                o = alt_readings.get((s.id, entity, quantity))
                if o is None:
                    continue
                base_step = _step_at(full, alt_pos[s.id])
                b = base_readings.get((base_step.id, entity, quantity)) if base_step else None
                if need_base and b is None:
                    continue
                if avoid and (
                    str(_ref(p.alternative_id, "observation", o)) in env.answers or (b is not None and str(_ref(eid, "observation", b)) in env.answers)
                ):
                    continue
                return entity, quantity, alt_pos[s.id], o, b
    return None


# ---------------------------------------------------------------------------- explanation


def _explanation(env: _Env, eid: str, why: list[str]) -> Iterator[Item]:
    full = env.episodes[eid]
    checks = {c.variant_id: c for c in env.ctx.pairs(full)}
    pairs = [pair_freeze(eid, c, env.episodes) for c in env.ctx.pairs(full) if c.qualifies]
    for p in sorted(pairs, key=lambda p: p.alternative_id):
        item = _matched_comparison(env, eid, p, checks[p.alternative_id].prefix_compared)
        if item is not None:
            yield item
        elif _matched_target(env, eid, p, need_base=True) is not None:
            why.append("every reading both matched runs record after the intervention starts is held back as another item's answer")
    if pairs:
        why.append("no public series has readings in both matched runs after the intervention starts")
    yield from _pattern_comparisons(env, eid, why)


def _matched_comparison(env: _Env, eid: str, p: PairFreeze, compared: int) -> Item | None:
    target = _matched_target(env, eid, p, need_base=True, avoid=True)
    names = env.names(eid)
    if target is None or p.omitted_intervention_id not in names:
        return None
    entity, quantity, t, alt_obs, base_obs = target
    full = env.episodes[eid]
    iname = env.intervention(eid, p.omitted_intervention_id)
    event = FactRef(episode_id=eid, key=f"event:{p.omitted_intervention_id}")
    base_ref, alt_ref = _ref(eid, "observation", base_obs), _ref(p.alternative_id, "observation", alt_obs)
    supplied = [
        Supplied(condition="as recorded", fact=base_ref, time=t, entity=entity, quantity=quantity, value=base_obs.value, unit=base_obs.unit, frame=base_obs.frame),
        Supplied(condition="intervention omitted", fact=alt_ref, time=t, entity=entity, quantity=quantity, value=alt_obs.value, unit=alt_obs.unit, frame=alt_obs.frame),
    ]
    public = env.public_keys[eid]
    bindings = [event] + ([base_ref] if base_ref.key in public else [])
    disclosed = [Disclosure(fact=s.fact, reason=SUPPLIED) for s in supplied if not (s.fact.episode_id == eid and s.fact.key in public)]
    alt = env.episodes[p.alternative_id]
    prefix = [_ref(eid, "step", s) for s in [_last_step_upto(full, p.onset)] if s] + [_ref(p.alternative_id, "step", s) for s in [_last_step_upto(alt, p.onset)] if s]
    tolerance, origin = _tolerance(full, entity, quantity, alt_obs.value, alt_obs.unit)
    va, vb = _with_unit(base_obs.value, base_obs.unit), _with_unit(alt_obs.value, alt_obs.unit)
    claims = [
        ReferenceClaim(
            kind="declared_change",
            text=f"The recorded run declares {iname.removeprefix('the declared ')} starting at {_at(full, p.onset)}; the alternative run is declared as the same episode with only this intervention omitted.",
            bindings=[event],
        ),
        ReferenceClaim(
            kind="fixed_conditions",
            text=f"Before the intervention starts, the two runs agree on all {compared} readings compared.",
            bindings=prefix or [event],
        ),
        ReferenceClaim(
            kind="matched_outcome",
            text=f"At {_at(full, t)}, the {quantity} of {entity} is {va} as recorded and {vb} with the intervention omitted.",
            bindings=[base_ref, alt_ref],
        ),
        ReferenceClaim(kind="supported_interpretation", text=_interpretation(base_obs, alt_obs, tolerance, origin), bindings=[base_ref, alt_ref]),
        ReferenceClaim(
            kind="remaining_uncertainty",
            text=(
                "This comparison isolates the declared omission within these recorded runs; it does not show how the intervention "
                "acts, or that the same holds outside these runs. One reading does not determine the rest of the behaviour."
            ),
            bindings=[base_ref, alt_ref],
        ),
    ]
    return _item(
        env,
        Family.EXPLANATION,
        "matched-comparison",
        eid,
        [p.alternative_id, base_ref.key, alt_ref.key],
        PublicPart(
            question=(
                f"Two runs of this episode are compared: as recorded, and with {iname} omitted while every other "
                f"condition and setting is unchanged. Using the two supplied readings of the {quantity} of {entity} at "
                f"{_at(full, t)}, explain what changed between the runs, what stayed the same, what the readings show, and what they cannot show."
            ),
            context_episode_ids=[eid],
            answer_spec=AnswerSpec(
                answer_type="claims",
                rule="Judged by a reviewer against the reference claims: what changed, what stayed the same, what the readings show, and the limits. Numbers must match the supplied readings.",
            ),
            bindings=bindings,
            disclosed=disclosed,
            supplied=supplied,
        ),
        PrivatePart(
            answer_text=" ".join(c.text for c in claims),
            answer_facts=[base_ref, alt_ref],
            claims=claims,
            derivation={
                "mode": "controlled",
                "alternative_id": p.alternative_id,
                "omitted_intervention_id": p.omitted_intervention_id,
                "onset": p.onset,
                "time": t,
                "prefix_readings_compared": compared,
                "series": [entity, quantity],
            },
        ),
        notes=[UNDECLARED_NOTE] if _undeclared(origin, tolerance) else [],
    )


def _last_step_upto(ep: Episode, t: float) -> Step | None:
    return next(iter(_steps_latest_first(ep, lambda s: step_positions(ep)[s.id] <= t)), None)


def _interpretation(base: Observation, alt: Observation, tolerance: Tolerance, origin: str) -> str:
    same = "Both runs give the same value at this reading; that does not show the runs are alike in every other respect."
    if isinstance(base.value, bool) or isinstance(alt.value, bool):
        return same if base.value == alt.value else "The value differs between the matched runs at this reading."
    d = distance(base.value, alt.value, tolerance.metric if tolerance.metric != "exact" else default_metric(alt.value))
    if d is None:
        return same if base.value == alt.value else "The readings differ between the matched runs."
    if d == 0:
        return same
    diff = f"The readings differ by {_with_unit(d, 'rad' if tolerance.metric == 'rotation_angle' else alt.unit)} ({tolerance.metric.replace('_', ' ')} distance)"
    if origin == "undeclared":
        return f"{diff}; the dataset declares no tolerance, so it gives no threshold for a meaningful difference."
    r = tolerance.absolute + tolerance.relative * magnitude(alt.value, tolerance.metric)
    if d <= r:
        return f"{diff}, within the dataset's tolerance of {number(r)}: a difference within tolerance is still a difference, not proof of no effect."
    return f"{diff}, outside the dataset's tolerance of {number(r)}, so the scorer tells the two runs apart at this reading."


def _patterns(env: _Env, eid: str) -> dict[tuple[str, str, TemporalRelation], list[Relation]]:
    """Type-level relations of an episode's public view: (source type, target type, relation) -> relations."""
    view = env.views[eid].episode
    types = {e.id: e.type for e in view.events}
    out: dict[tuple, list[Relation]] = defaultdict(list)
    for r in view.relations:
        if r.source_id != r.target_id and _usable(r) and r.source_id in types and r.target_id in types:
            out[(types[r.source_id], types[r.target_id], r.relation)].append(r)
    return out


def _pattern_comparisons(env: _Env, eid: str, why: list[str]) -> Iterator[Item]:
    mine = _patterns(env, eid)
    partners = {o: _patterns(env, o) for o in env.same_split(eid)}
    keys = sorted(mine, key=lambda k: (k[2] is TemporalRelation.UNRELATED, k[0], k[1], k[2].value))
    found = False
    for key in keys:
        candidates = [o for o, pats in partners.items() if key in pats]
        if not candidates:
            continue
        partner = min(candidates, key=lambda o: (-len(mine.keys() & partners[o].keys()), o))
        found = True
        yield _pattern_item(env, eid, partner, key, mine, partners[partner])
    if not found:
        why.append("no episode in the same split records, in public, a relation pattern this episode also records")


def _pattern_text(env: _Env, key) -> str:
    return _PATTERN_TEXT[key[2]].format(a=env.type_name(key[0]), b=env.type_name(key[1]))


def _pattern_item(env: _Env, eid: str, partner: str, key, mine: dict, theirs: dict) -> Item:
    a, b = key[0], key[1]
    near = lambda pats: {k for k in pats if k != key and ({k[0], k[1]} & {a, b})}  # noqa: E731
    near_mine, near_theirs = near(mine), near(theirs)
    shared, only_mine, only_theirs = near_mine & near_theirs, near_mine - near_theirs, near_theirs - near_mine
    order = lambda ks: sorted(ks, key=lambda k: (k[0], k[1], k[2].value))  # noqa: E731
    refs = lambda ep, pats, ks: [_ref(ep, "relation", r) for k in order(ks) for r in sorted(pats[k], key=relation_key)]  # noqa: E731
    anchor = refs(eid, mine, [key]) + refs(partner, theirs, [key])
    listing = lambda ks: "; ".join(_pattern_text(env, k) for k in order(ks))  # noqa: E731
    na, nb = env.type_name(a), env.type_name(b)
    # A cut episode shows only part of its record: "only X records" is claimed of the parts shown.
    partial = env.partial(eid, partner)
    lead = "Of the relations shown, " if partial else ""

    def sentence(text: str) -> str:
        return lead + text if partial else text[0].upper() + text[1:]

    claims = [
        ReferenceClaim(kind="shared_pattern", text=f"Both episodes record that {_pattern_text(env, key)}.", bindings=anchor),
        ReferenceClaim(
            kind="shared_context",
            text=sentence(f"both also record: {listing(shared)}." if shared else f"apart from this, the two episodes record no relation involving {na} or {nb} in common."),
            bindings=(refs(eid, mine, shared) + refs(partner, theirs, shared)) or anchor,
        ),
        ReferenceClaim(
            kind="only_in_episode",
            text=sentence(f"only episode {eid} records: {listing(only_mine)}." if only_mine else f"episode {eid} records no other relation involving {na} or {nb}."),
            bindings=refs(eid, mine, only_mine) or anchor,
        ),
        ReferenceClaim(
            kind="only_in_partner",
            text=sentence(f"only episode {partner} records: {listing(only_theirs)}." if only_theirs else f"episode {partner} records no other relation involving {na} or {nb}."),
            bindings=refs(partner, theirs, only_theirs) or anchor,
        ),
        ReferenceClaim(
            kind="remaining_uncertainty",
            text=(
                "The two episodes were recorded independently; this says what they share and how they differ, not why. "
                "Relations are as each source states them; nothing is inferred by transitivity."
                + (" Relations held back from either episode are not compared." if partial else "")
            ),
            bindings=anchor,
        ),
    ]
    return _item(
        env,
        Family.EXPLANATION,
        "pattern-comparison",
        eid,
        [partner, a, b, key[2].value],
        PublicPart(
            question=(
                f"Episodes {eid} and {partner} both record that {_pattern_text(env, key)}. Using only the relations "
                f"{'shown for' if partial else 'recorded in'} the two episodes, say what they share about {na} and {nb} and how they differ. "
                "Do not explain why."
            ),
            context_episode_ids=[eid, partner],
            answer_spec=AnswerSpec(
                answer_type="claims",
                rule="Judged by a reviewer against the reference claims; the answer must stay with what is shared and what differs, without causes.",
            ),
            bindings=anchor,
        ),
        PrivatePart(
            answer_text=" ".join(c.text for c in claims),
            answer_facts=sorted({str(f): f for c in claims for f in c.bindings}.values(), key=str),
            claims=claims,
            derivation={"mode": "pattern", "partner": partner, "pattern": [a, b, key[2].value], "shared": len(shared), "only_here": len(only_mine), "only_partner": len(only_theirs)},
        ),
        notes=["a comparison between independently recorded episodes, with no controlled difference"],
    )


# ---------------------------------------------------------------------------- clarification


def _clarification(env: _Env, eid: str, why: list[str]) -> Iterator[Item]:
    """Candidates whose disjointness the dataset's own scoring certifies come first (a declared
    tolerance, or answers compared exactly by nature: flags and sets); then those that are
    disjoint only because no tolerance is declared."""
    tried = {"entity": 0, "time": 0, "episode": 0}
    for declared in (True, False):
        yield from _withheld_entity(env, eid, tried, declared)
        yield from _withheld_time(env, eid, tried, declared)
        if declared:
            yield from _withheld_episode(env, eid, tried)
    why.append(
        "no withheld selector has two completions whose answers are disjoint under the dataset's scoring "
        f"(candidates tried: {tried['entity']} entity, {tried['time']} time, {tried['episode']} episode)"
    )


def _show(value) -> str:
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return "{" + ", ".join(value) + "}"
    return number(value)


def _certificate(i: int, j: int, a, b, tolerance: Tolerance, origin: str | None) -> Certificate | None:
    ok, separation, radii = disjoint(a, b, tolerance)
    if not ok:
        return None
    if tolerance.metric == "exact":
        statement = f"The two answers differ ({_show(a)} vs {_show(b)}), so no single answer matches both under exact comparison."
    elif origin == "undeclared":
        statement = f"The answers are {number(separation)} apart ({tolerance.metric.replace('_', ' ')}); the dataset declares no tolerance, so they are disjoint only under exact comparison."
    else:
        statement = (
            f"Under the dataset's tolerance the answers' acceptance regions do not meet: separation {number(separation)} "
            f"({tolerance.metric.replace('_', ' ')}) is greater than the sum of radii {number(sum(radii))}."
        )
    return Certificate(witnesses=[i, j], metric=tolerance.metric, separation=separation, radii=radii, tolerance_origin=origin, statement=statement)


def _first_disjoint(values: list, tolerance: Tolerance, origin: str | None) -> Certificate | None:
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            cert = _certificate(i, j, values[i], values[j], tolerance, origin)
            if cert:
                return cert
    return None


def _wanted(origin: str | None, tolerance: Tolerance, declared: bool) -> bool:
    return (not _undeclared(origin, tolerance)) == declared


def _withheld_entity(env: _Env, eid: str, tried: dict, declared: bool) -> Iterator[Item]:
    view = env.views[eid].episode
    order: dict[str, int] = {}
    for i, (_, q) in enumerate(_series_order(view)):
        order.setdefault(q, i)
    groups: dict[tuple, dict[str, Observation]] = defaultdict(dict)
    for (step_id, entity, quantity), o in _readings(view).items():
        groups[(step_id, quantity, o.unit, o.frame)][entity] = o
    pos = step_positions(view)
    keys = sorted((k for k, ents in groups.items() if len(ents) > 1), key=lambda k: (-pos[k[0]], order.get(k[1], len(order)), k[1], str(k[2]), str(k[3])))
    steps = {s.id: s for s in view.steps}
    for step_id, quantity, unit, frame in keys:
        obs = [groups[(step_id, quantity, unit, frame)][e] for e in sorted(groups[(step_id, quantity, unit, frame)])]
        scored = [_tolerance(view, o.entity_id, quantity, o.value, o.unit) for o in obs]
        if any(s != scored[0] for s in scored):
            continue  # entities scored differently cannot share one certificate
        tolerance, origin = scored[0]
        if not _wanted(origin, tolerance, declared):
            continue
        tried["entity"] += 1
        cert = _first_disjoint([o.value for o in obs], tolerance, origin)
        if cert is None:
            continue
        step = steps[step_id]
        when = _step_text(view, step)
        ents = [o.entity_id for o in obs]
        completions = [
            Completion(
                value=o.entity_id,
                reply=f"I mean {o.entity_id}.",
                resolved_question=f"At the observed time {when}, what is the {quantity} of {o.entity_id}{_units(unit, frame)}?",
                answer=o.value,
                answer_text=f"The {quantity} of {o.entity_id} at {when} is {_with_unit(o.value, unit)}.",
                answer_facts=[_ref(eid, "observation", o)],
            )
            for o in obs
        ]
        yield _clarification_item(
            env, eid, "withheld-entity", [step_id, quantity, unit, frame],
            f"At the observed time {when}, what is the {quantity}{_units(unit, frame)}?",
            [eid], _readout_spec(view, obs[0], tolerance, origin, "After the reply, read the named entity's value at the named time; the reference is the recorded value."),
            [_ref(eid, "step", step)],
            Withheld(selector="entity", options=ents, reference_question=f"Which one do you mean: {', '.join(ents)}?", acceptable=ACCEPTABLE.format(selector="entity")),
            completions, cert, origin, tolerance,
        )


def _withheld_time(env: _Env, eid: str, tried: dict, declared: bool) -> Iterator[Item]:
    view = env.views[eid].episode
    readings = _readings(view)
    pos = step_positions(view)
    chronological = sorted(view.steps, key=lambda s: (pos[s.id], s.id))
    for entity, quantity in _series_order(view):
        series = [(s, readings[(s.id, entity, quantity)]) for s in chronological if (s.id, entity, quantity) in readings]
        if len(series) < 2:
            continue
        tolerance, origin = _tolerance(view, entity, quantity, series[-1][1].value, series[-1][1].unit)
        if not _wanted(origin, tolerance, declared):
            continue
        tried["time"] += 1
        latest = series[-1]
        pair = next(((early, latest) for early in series[:-1] if _certificate(0, 1, early[1].value, latest[1].value, tolerance, origin)), None)
        if pair is None:
            continue
        cert = _certificate(0, 1, pair[0][1].value, pair[1][1].value, tolerance, origin)
        o0 = pair[0][1]
        completions = [
            Completion(
                value=pos[s.id],
                reply=f"I mean the reading at {_step_text(view, s)}.",
                resolved_question=f"At the observed time {_step_text(view, s)}, what is the {quantity} of {entity}{_units(o.unit, o.frame)}?",
                answer=o.value,
                answer_text=f"The {quantity} of {entity} at {_step_text(view, s)} is {_with_unit(o.value, o.unit)}.",
                answer_facts=[_ref(eid, "observation", o)],
            )
            for s, o in pair
        ]
        yield _clarification_item(
            env, eid, "withheld-time", [entity, quantity, pair[0][0].id, pair[1][0].id],
            f"What is the {quantity} of {entity}{_units(o0.unit, o0.frame)}?",
            [eid], _readout_spec(view, o0, tolerance, origin, "After the reply, read the series at the named time; the reference is the recorded value."),
            [],
            Withheld(selector="time", reference_question=f"At which observed time should I read the {quantity} of {entity}?", acceptable=ACCEPTABLE.format(selector="time")),
            completions, cert, origin, tolerance,
            notes=["any other observed time is also a valid reply; the two completions shown certify the ambiguity"],
        )


def _successors(env: _Env, eid: str) -> dict[str, tuple[set[str], list[Relation], list[Event]]]:
    """event type -> (types it is stated to come directly before, those relations, its events), public view only."""
    view = env.views[eid].episode
    types = {e.id: e.type for e in view.events}
    out: dict[str, tuple[set, list, list]] = {}
    for e in view.events:
        out.setdefault(e.type, (set(), [], []))[2].append(e)
    for r in view.relations:
        if r.relation is TemporalRelation.BEFORE and _usable(r) and r.source_id in types and r.target_id in types and r.source_id != r.target_id:
            succ, rels, _ = out[types[r.source_id]]
            succ.add(types[r.target_id])
            rels.append(r)
    return out


def _withheld_episode(env: _Env, eid: str, tried: dict) -> Iterator[Item]:
    mine = _successors(env, eid)
    partners = {o: _successors(env, o) for o in env.same_split(eid)}
    for t in sorted(k for k, v in mine.items() if v[0]):
        for other in sorted(partners):
            theirs = partners[other].get(t)
            if theirs is None:
                continue  # the type does not occur there, so that episode is no completion
            tried["episode"] += 1
            if theirs[0] == mine[t][0]:
                continue
            name = env.type_name(t)
            partial = env.partial(eid, other)
            completions = []
            for ep_id, (succ, rels, events) in ((eid, mine[t]), (other, theirs)):
                answer = sorted(succ)
                facts = [_ref(ep_id, "relation", r) for r in sorted(rels, key=relation_key)] or [_ref(ep_id, "event", e) for e in events]
                where = f"In the part of episode {ep_id} shown" if partial else f"In episode {ep_id}"
                completions.append(
                    Completion(
                        value=ep_id,
                        reply=f"I mean episode {ep_id}.",
                        resolved_question=f"{where}, which event types does the source state come after {name}?",
                        answer=answer,
                        answer_text=(f"{where}, the source states that {name} comes before: " + ", ".join(env.type_name(x) for x in answer) + ".")
                        if answer
                        else f"{where}, the source states no event that {name} comes before.",
                        answer_facts=facts,
                    )
                )
            cert = _certificate(0, 1, completions[0].answer, completions[1].answer, Tolerance(metric="exact"), None)
            yield _clarification_item(
                env, eid, "withheld-episode", [other, t],
                f"Which event types does the source state come after {name}?" + (" Only the part of an episode shown counts." if partial else ""),
                [eid, other],
                AnswerSpec(
                    answer_type="set",
                    rule=(
                        "After the reply, the reference is the set of event types the chosen episode's source states come after the named type"
                        + (", in the part shown" if partial else "")
                        + " ('before' relations as stated, nothing inferred). Compared as sets."
                    ),
                ),
                [_ref(ep, "event", e) for ep, (_, _, events) in ((eid, mine[t]), (other, theirs)) for e in sorted(events, key=lambda e: e.id)],
                Withheld(
                    selector="episode", options=[eid, other], reference_question=f"Which episode do you mean: {eid} or {other}?",
                    acceptable=ACCEPTABLE.format(selector="episode"),
                ),
                completions, cert, None, Tolerance(metric="exact"),
            )
            break  # one partner per event type


def _clarification_item(env, eid, kind, identity, question, context, spec, bindings, withheld, completions, cert, origin, tolerance, notes=None) -> Item:
    resolved = completions[0]
    return _item(
        env,
        Family.CLARIFICATION,
        kind,
        eid,
        identity,
        PublicPart(question=question, context_episode_ids=context, answer_spec=spec, bindings=bindings, clarification=ClarificationPrompt(instruction=CLARIFY)),
        PrivatePart(
            answer_text=f"Ask which {withheld.selector} is meant, e.g. \"{withheld.reference_question}\" Recorded reply: {resolved.reply} {resolved.answer_text}",
            withheld=withheld,
            completions=completions,
            resolved=0,
            certificate=cert,
            derivation={"rule": f"withheld {withheld.selector} with disjoint completions", "completions": len(completions)},
        ),
        notes=[*(notes or []), *([UNDECLARED_NOTE] if _undeclared(origin, tolerance) else [])],
    )


# ---------------------------------------------------------------------------- items


def _item(env: _Env, family: Family, kind: str, eid: str, identity, public: PublicPart, private: PrivatePart, notes: list[str] | None = None) -> Item:
    eligible, weak, caveats = episode_quality(family, env.episodes[eid], env.ctx)
    if not eligible:
        raise ItemLeak(f"{eid} is no longer eligible for {family.value}; the evidence check differs from Gate 2")
    facts = [*private.answer_facts, *(f for c in private.completions for f in c.answer_facts)]
    objects = [env.fact(f) for f in facts]
    return Item(
        item_id=Item.make_id(family, kind, [eid, identity]),
        family=family,
        kind=kind,
        episode_id=eid,
        split=env.frozen[eid].split,
        public=public,
        private=private,
        quality=ItemQuality(
            family_status=env.statuses[family],
            weaknesses=weak,
            caveats=caveats,
            answer_evidence=_answer_evidence(objects),
            derived_facts=sum(getattr(o, "provenance", None) is Provenance.DERIVED for o in objects),
            notes=list(dict.fromkeys(notes or [])),
        ),
    )


def _answer_evidence(facts: list) -> str:
    if not facts or not all(getattr(f, "evidence", None) for f in facts):
        return "labels-only"
    gold = all(any(p.provenance is Provenance.GOLD for p in f.evidence) for f in facts)
    return "source" if gold else "linked"


BUILDERS: dict[Family, Callable[[_Env, str, list[str]], Iterator[Item]]] = {
    Family.DIRECT: _direct,
    Family.PREDICTIVE: _predictive,
    Family.COUNTERFACTUAL: _counterfactual,
    Family.EXPLANATION: _explanation,
    Family.CLARIFICATION: _clarification,
}

# Private facts a family may name in its public part, by fact kind.
DISCLOSABLE = {Family.PREDICTIVE: {"step"}, Family.COUNTERFACTUAL: {"step"}, Family.EXPLANATION: {"observation"}}


def build_items(
    dataset: TraceDataset,
    plan: FreezePlan,
    seal: PrivateSeal,
    views: dict[str, PublicView],
    statuses: dict[Family, Status],
    language_digest: str,
    description_set: str | None,
    options: ItemOptions,
) -> ItemSet:
    env = _Env(dataset, plan, seal, views, statuses)
    items: list[Item] = []
    skipped: list[Skip] = []
    # in Family order: explanations come after the predictive and counterfactual answers they must not show
    for ff in sorted(plan.families, key=lambda f: list(Family).index(f.family)):
        for eid in ff.episode_ids:
            why: list[str] = []
            made: dict[str, Item] = {}
            candidates = BUILDERS[ff.family](env, eid, why)
            while len(made) < options.max_per_episode:
                item = next(candidates, None)
                if item is None:
                    break
                made.setdefault(item.item_id, item)
            if made:
                items += made.values()
                for item in made.values():
                    env.hold(item)
            else:
                skipped.append(Skip(family=ff.family, episode_id=eid, reason="; ".join(dict.fromkeys(why)) or "no candidate"))
    problems = [p for item in items for p in audit_item(item, env)] + audit_set(items, env)
    if problems:
        raise ItemLeak("; ".join(problems[:5]))
    return ItemSet(
        freeze_seal=plan.seal,
        language_digest=language_digest,
        description_set=description_set,
        options=options,
        items=items,
        skipped=skipped,
    )


def verify_items(
    stored: ItemSet,
    dataset: TraceDataset,
    plan: FreezePlan,
    seal: PrivateSeal,
    views: dict[str, PublicView],
    statuses: dict[Family, Status],
    language_digest: str,
) -> None:
    """Rebuild from the frozen run; any difference in any item is refused."""
    if stored.version != ITEMS_VERSION:
        raise ItemsMismatch(f"items {stored.version} were made by another version ({ITEMS_VERSION} now)")
    if stored.freeze_seal != plan.seal:
        raise ItemsMismatch("items were made for a different freeze")
    if stored.language_digest != language_digest:
        raise ItemsMismatch("items were made with a different event language; build them again")
    rebuilt = build_items(dataset, plan, seal, views, statuses, language_digest, stored.description_set, stored.options)
    if rebuilt.skipped != stored.skipped or len(rebuilt.items) != len(stored.items):
        raise ItemsMismatch("items cover different episodes than the frozen run yields")
    for new, old in zip(rebuilt.items, stored.items):
        if new != old:
            raise ItemsMismatch(f"item {old.item_id} differs from its deterministic reconstruction")


# ---------------------------------------------------------------------------- audit


def shown_facts(item: Item) -> list[FactRef]:
    """Private facts an item shows on purpose: disclosed, or supplied with the question."""
    return [*(d.fact for d in item.public.disclosed), *(s.fact for s in item.public.supplied)]


def held_answers(item: Item, public_keys: dict[str, set[str]]) -> list[FactRef]:
    """What an item holds back as its answer: its answer facts that are neither public nor shown by itself."""
    shown = {str(f) for f in shown_facts(item)}
    answers = [*item.private.answer_facts, *(f for c in item.private.completions for f in c.answer_facts)]
    return [f for f in answers if f.key not in public_keys.get(f.episode_id, set()) and str(f) not in shown]


def audit_set(items: list[Item], env: _Env) -> list[str]:
    """No item may show what another item holds back as its answer: the public half of an item
    set must never contain an answer, whichever items are shown together."""
    shown: dict[str, list[str]] = defaultdict(list)
    for item in items:
        for ref in shown_facts(item):
            shown[str(ref)].append(item.item_id)
    out = []
    for item in items:
        for ref in held_answers(item, env.public_keys):
            others = [i for i in shown.get(str(ref), []) if i != item.item_id]
            if others:
                out.append(f"{item.item_id}: its answer {ref} is shown by {others[0]}")
    return out


def audit_item(item: Item, env: _Env) -> list[str]:
    """Every way an item could break the frozen boundary or misstate what it rests on."""
    out: list[str] = []
    tag = f"{item.item_id} ({item.episode_id})"
    host = item.episode_id
    if host not in env.family_episodes.get(item.family, set()):
        out.append(f"{tag}: the freeze does not keep this episode for {item.family.value}")
        return out
    if item.split != env.frozen[host].split:
        out.append(f"{tag}: split differs from the episode's frozen split")
    context = item.public.context_episode_ids
    if host not in context or any(c not in env.views for c in context):
        out.append(f"{tag}: context episodes are not frozen public views")
        return out
    if any(env.frozen[c].split != env.frozen[host].split for c in context):
        out.append(f"{tag}: context episodes span several splits")
    alternatives = {alt for alt, base in env.plan.reserved.items() if base in context}

    def exists(ref: FactRef) -> bool:
        return (ref.episode_id in context or ref.episode_id in alternatives) and env.fact(ref) is not None

    def public(ref: FactRef) -> bool:
        return ref.episode_id in context and ref.key in env.public_keys[ref.episode_id]

    every = [
        *item.public.bindings,
        *(d.fact for d in item.public.disclosed),
        *(s.fact for s in item.public.supplied),
        *item.private.answer_facts,
        *(f for c in item.private.claims for f in c.bindings),
        *(f for c in item.private.completions for f in c.answer_facts),
    ]
    missing = [str(f) for f in every if not exists(f)]
    if missing:
        out.append(f"{tag}: refers to facts outside its episodes: {missing[:3]}")
        return out
    hidden = [str(f) for f in item.public.bindings if not public(f)]
    if hidden:
        out.append(f"{tag}: a public binding is private: {hidden[:3]}")
    disclosed = {str(d.fact) for d in item.public.disclosed}
    allowed = DISCLOSABLE.get(item.family, set())
    for d in item.public.disclosed:
        if public(d.fact):
            out.append(f"{tag}: {d.fact} is public, so it is a binding, not a disclosure")
        if d.fact.key.split(":", 1)[0] not in allowed:
            out.append(f"{tag}: {item.family.value} may not disclose {d.fact}")
    shown = {str(f) for f in item.public.bindings} | disclosed
    if any(str(s.fact) not in shown for s in item.public.supplied):
        out.append(f"{tag}: a supplied reading is neither public nor disclosed")
    answers = [*item.private.answer_facts, *(f for c in item.private.completions for f in c.answer_facts)]
    if any(not _usable(env.fact(f)) for f in answers):
        out.append(f"{tag}: an answer rests on a model prediction")
    if item.family in (Family.DIRECT, Family.CLARIFICATION):
        leaked = [str(f) for f in answers if not public(f)]
        if leaked:
            out.append(f"{tag}: answer facts must be public for {item.family.value}: {leaked[:3]}")
    elif item.family is Family.PREDICTIVE:
        bad = [str(f) for f in answers if f.episode_id != host or f.key not in env.sealed.get(host, set())]
        if bad or not answers:
            out.append(f"{tag}: predictive answers must be sealed facts of the episode: {bad[:3]}")
    elif item.family is Family.COUNTERFACTUAL:
        bad = [str(f) for f in answers if env.plan.reserved.get(f.episode_id) != host or f.key not in env.sealed.get(f.episode_id, set())]
        if bad or not answers:
            out.append(f"{tag}: counterfactual answers must be sealed facts of a matched alternative: {bad[:3]}")
    if item.family in (Family.PREDICTIVE, Family.COUNTERFACTUAL) and {str(f) for f in answers} & shown:
        out.append(f"{tag}: the answer is named in the public part")
    if item.family is Family.CLARIFICATION:
        p = item.private
        if item.public.clarification is None or p.withheld is None:
            out.append(f"{tag}: clarification needs the public instruction and a private record of the withheld selector")
        elif len(p.completions) < 2 or p.certificate is None or p.resolved is None or not 0 <= p.resolved < len(p.completions):
            out.append(f"{tag}: clarification needs two completions, a certificate and a resolved reply")
        elif any(not 0 <= i < len(p.completions) for i in p.certificate.witnesses) or len(set(p.certificate.witnesses)) != 2:
            out.append(f"{tag}: the certificate's witnesses are not two completions")
    if item.family is Family.EXPLANATION and (not item.private.claims or any(not c.bindings for c in item.private.claims)):
        out.append(f"{tag}: every explanation claim must rest on facts")
    return out
