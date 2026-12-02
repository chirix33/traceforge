"""Public view -> deterministic event and relation language (Stage 5). Domain-agnostic.

Generalises SimPhysQA's event-language contract (``events.py``,
``event_language.py``, ``event_descriptions.py``) from its four declared
controller laws to any canonical trace:

* Timed episodes: every event is placed against every observed step by exact
  decimal comparison of the supplied numbers. An event whose end is later than
  its start is a half-open interval [start, end): a step is "during" it from
  the start up to, but not including, the end. Any other timed event is a
  point. No tolerance, rounding, interpolation or nearest-step matching. A
  start or end strictly between two steps is reported on its own; no step is
  invented for it.
* Order-only episodes: each public relation is restated as the source gives
  it, with the source's own label. Nothing is inferred by transitivity; a pair
  given more than one relation is flagged, not resolved.

Only the public view is read. Timing statements never say that an event was
applied, what it caused, or that its effects ended. Domain semantics such as
a controller's phases are not guessed here: an adapter that knows them emits
them as events of their own.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal

from traceforge.describe.models import EpisodeDescription, Sentence
from traceforge.describe.projection import ordinal_layout
from traceforge.freeze.boundary import fact_index, relation_key
from traceforge.freeze.models import PublicView
from traceforge.language.models import (
    LANGUAGE_VERSION,
    BetweenLink,
    Boundary,
    Claim,
    ComposedClaim,
    ComposedEpisode,
    ComposedSentence,
    EpisodeLanguage,
    LanguageLayer,
    StepLink,
    UnitLanguage,
)
from traceforge.trace.display import number
from traceforge.trace.model import Episode, Event, EventRole, Provenance, Step, TemporalRelation, TimeModel
from traceforge.trace.timeline import as_utc, step_time, time_unit

ROLE_NOUN = {EventRole.INTERVENTION: "intervention", EventRole.CONTROL: "control input", EventRole.OCCURRENCE: "event"}
SCHEDULE_CAVEAT = "A declared schedule alone does not show that it was applied or what effect it had."
TIMING_CAVEAT = "timing alone does not show that it was applied or what effect it had"
_NOT_GIVEN = {
    Provenance.DERIVED: "It is derived from the source's declarations, not given by the source as an event.",
    Provenance.PREDICTED: "It is predicted by a model, not given by the source.",
}
MAX_NAME = 60  # longer source labels are quoted as a description instead of used as a name


class LanguageMismatch(ValueError):
    """Stored event language differs from what the public views produce now."""


# ---------------------------------------------------------------------------- layer


def build_layer(views: dict[str, PublicView], vocabulary: dict[str, str], freeze_seal: str) -> LanguageLayer:
    return LanguageLayer(freeze_seal=freeze_seal, episodes={eid: build_language(v, vocabulary) for eid, v in views.items()})


def verify_layer(views: dict[str, PublicView], vocabulary: dict[str, str], freeze_seal: str, layer: LanguageLayer) -> None:
    """Rebuild from the public views; any difference in any claim, link or text is refused."""
    if layer.version != LANGUAGE_VERSION:
        raise LanguageMismatch(f"event language {layer.version} was made by another version ({LANGUAGE_VERSION} now)")
    if layer.freeze_seal != freeze_seal:
        raise LanguageMismatch("event language was made for a different freeze")
    rebuilt = build_layer(views, vocabulary, freeze_seal)
    if set(rebuilt.episodes) != set(layer.episodes):
        raise LanguageMismatch("event language covers different episodes than the freeze")
    for eid, episode in rebuilt.episodes.items():
        if episode != layer.episodes[eid]:
            raise LanguageMismatch(f"event language of episode {eid} differs from its deterministic reconstruction")


def build_language(view: PublicView, vocabulary: dict[str, str]) -> EpisodeLanguage:
    ep = view.episode
    names = event_names(ep, vocabulary)
    if ep.time_model is TimeModel.ORDINAL:
        out = _ordinal(ep, names, vocabulary)
    else:
        out = _timed(ep, names, vocabulary)
    known = fact_index(ep)
    for claim in out.claims():
        missing = [b for b in claim.bindings if b not in known]
        if missing or not claim.bindings:
            raise ValueError(f"claim {claim.claim_id} binds facts outside the public view: {missing or 'none'}")
    return out


def event_names(ep: Episode, vocabulary: dict[str, str]) -> dict[str, str]:
    """Readable name per event: vocabulary name, else a short label, else the type.
    Names shared by several events get their entities ("torque of joint_1"), then their ids."""
    names = {}
    for e in ep.events:
        label = (e.label or "").strip()
        names[e.id] = vocabulary.get(e.type) or (label if label and len(label) <= MAX_NAME else e.type)

    def shared(current: dict[str, str]) -> set[str]:
        counts = defaultdict(int)
        for name in current.values():
            counts[name] += 1
        return {eid for eid, name in current.items() if counts[name] > 1}

    events = {e.id: e for e in ep.events}
    for eid in shared(names):
        if events[eid].entity_ids:
            names[eid] = f"{names[eid]} of {', '.join(events[eid].entity_ids)}"
    for eid in shared(names):
        if names[eid] != eid:
            names[eid] = f"{names[eid]} ({eid})"
    return names


def _targets(e: Event, name: str) -> str:
    """' on joint_1' / ' involving actor', unless the name already carries the entities."""
    if not e.entity_ids or f" of {', '.join(e.entity_ids)}" in name:
        return ""
    return (" involving " if e.role is EventRole.OCCURRENCE else " on ") + ", ".join(e.entity_ids)


def _subject(e: Event, name: str) -> str:
    """'Declared intervention push', or 'Declared scheduled intervention' when the name already says what it is."""
    lead = "Declared" if e.scheduled else "Recorded"
    noun = ROLE_NOUN[e.role]
    if name.lower().split(" (")[0].endswith(noun):
        return f"{lead} {name}"
    return f"{lead} {noun} {name}"


def _description(e: Event, name: str, timing: str | None, vocabulary: dict[str, str]) -> str:
    text = _subject(e, name)
    if e.type not in name and e.type.replace("_", " ").lower() != name.lower():
        text += f" ({e.type})"
    text += _targets(e, name)
    if timing:
        text += f" {timing}"
    if e.parameters:
        parts = []
        for q in e.parameters:
            part = q.name + (f" of {q.entity_id}" if q.entity_id and q.entity_id not in e.entity_ids else "")
            part += f" {number(q.value)}" + (f" {q.unit}" if q.unit else "") + (f" ({q.frame} frame)" if q.frame else "")
            parts.append(part)
        text += ": " + "; ".join(parts)
    text += "."
    if e.provenance is not Provenance.GOLD:
        text += " " + _NOT_GIVEN[e.provenance]
    label = (e.label or "").strip()
    if label and label not in name and label != vocabulary.get(e.type):
        text += f" Description: {label}" + ("" if label.endswith((".", "!", "?")) else ".")
    if e.scheduled:
        text += " " + SCHEDULE_CAVEAT
    return text


# ---------------------------------------------------------------------------- timed


@dataclass
class _Timing:
    start: Decimal | None
    end: Decimal | None  # equals start for a point
    start_text: str | None
    end_text: str | None

    @property
    def interval(self) -> bool:
        return self.start is not None and self.end is not None and self.end > self.start


class _Clock:
    """Exact positions and display text for steps and event times of one episode."""

    def __init__(self, ep: Episode):
        unit = time_unit(ep)
        self.unit = f" {unit}" if unit else ""
        self.steps = {s.id: s for s in ep.steps}
        # a timestamped episode reads as seconds since its first timestamp (trace.timeline)
        self.clock = {s.id: step_time(ep, s) for s in ep.steps} if ep.time_model is TimeModel.TIMESTAMPED else {}

    def _t(self, s: Step) -> float | None:
        return s.t if s.t is not None else self.clock.get(s.id)

    def position(self, s: Step) -> Decimal:
        if self._t(s) is not None:
            return Decimal(str(self._t(s)))
        if s.timestamp is not None:
            return Decimal(str(as_utc(s.timestamp).timestamp()))
        return Decimal(s.index)

    def step_text(self, s: Step) -> str:
        if self._t(s) is not None:
            return number(self._t(s)) + self.unit
        if s.timestamp is not None:
            return s.timestamp.isoformat()
        return f"step {s.index}"

    def bare(self, s: Step) -> str:
        return number(self._t(s)) if self._t(s) is not None else self.step_text(s)

    def timing(self, e: Event) -> _Timing:
        def at(t, step_id):
            if t is not None:
                return Decimal(str(t)), number(t)
            if step_id and step_id in self.steps:
                s = self.steps[step_id]
                return self.position(s), self.bare(s)
            return None, None

        start, start_text = at(e.t_start, e.step_id)
        end, end_text = at(e.t_end, e.end_step_id)
        if end is None:
            end, end_text = start, start_text
        return _Timing(start, end, start_text, end_text)

    def span(self, timing: _Timing) -> str | None:
        if timing.start is None:
            return None
        if timing.interval:
            return f"during [{timing.start_text}, {timing.end_text}){self.unit}"
        return f"at {timing.start_text}{self.unit}"


def _lower(text: str) -> str:
    return text[:1].lower() + text[1:]


def _relationship(t: Decimal, timing: _Timing) -> str:
    if t < timing.start:
        return "before"
    if timing.interval:
        return "during" if t < timing.end else "after"
    return "at" if t == timing.start else "after"


def _stretch(clock: _Clock, inside: list[Step], total: int) -> str:
    """The observed steps inside an event: contiguous by construction (half-open interval, sorted steps)."""
    if len(inside) == 1:
        return f"at the observed step {clock.step_text(inside[0])}"
    every = "every observed step" if len(inside) == total else f"{len(inside)} observed steps"
    return f"at {every}, from {clock.step_text(inside[0])} to {clock.step_text(inside[-1])}"


def _timed(ep: Episode, names: dict[str, str], vocabulary: dict[str, str]) -> EpisodeLanguage:
    clock = _Clock(ep)
    steps = sorted(ep.steps, key=clock.position)
    units = {s.id: UnitLanguage(unit_id=s.id) for s in steps}
    summary: list[Claim] = []
    step_links: list[StepLink] = []
    between_links: list[BetweenLink] = []
    for e in ep.events:
        ekey, name = f"event:{e.id}", names[e.id]
        timing = clock.timing(e)
        span = clock.span(timing)
        description = _description(e, name, span, vocabulary)
        if timing.start is None:
            description += " Its timing is not given, so no observed step is linked to it."
        summary.append(Claim.make("event_description", description, [ekey]))
        if timing.start is None or not steps:
            continue
        subject = _subject(e, name)
        targets = _targets(e, name) if e.role is not EventRole.OCCURRENCE else ""
        rel = [(s, _relationship(clock.position(s), timing)) for s in steps]
        step_links.extend(StepLink(step_id=s.id, event_id=e.id, relationship=r) for s, r in rel)
        summary.append(_schedule_claim(clock, subject, ekey, e.scheduled, timing, rel))

        for i, (s, r) in enumerate(rel):
            skey = f"step:{s.id}"
            text = None
            # Statuses are stated where they change; step_links keep every step.
            if r == "during" and i == 0:
                text = (
                    f"At the first observed step, {_lower(subject)} is already scheduled active{targets}; {TIMING_CAVEAT}."
                    if e.scheduled
                    else f"At the first observed step, {_lower(subject)} is already in progress."
                )
            elif r == "during" and rel[i - 1][1] != "during":
                text = (
                    f"At this step, {_lower(subject)} becomes scheduled active{targets}; {TIMING_CAVEAT}."
                    if e.scheduled
                    else f"At this step, {_lower(subject)} is in progress."
                )
            elif r == "at":
                text = f"{subject} falls at this step" + (f"; {TIMING_CAVEAT}." if e.scheduled else ".")
            elif r == "after" and timing.interval and (i == 0 or rel[i - 1][1] != "after"):
                text = (
                    f"The scheduled interval of {_lower(subject)} has ended; this does not show that its effects have ended."
                    if e.scheduled
                    else f"{subject} has ended at this step; this does not show that its effects have ended."
                )
            elif r == "before" and i == len(rel) - 1:
                text = f"{subject}{targets} has not yet started at this step."
            if text:
                units[s.id].claims.append(Claim.make("step_event", text, [skey, ekey]))
            if i == 0:
                continue
            p = steps[i - 1]
            lo, hi = clock.position(p), clock.position(s)
            boundaries = []
            if lo < timing.start < hi:
                boundaries.append(Boundary(kind="start" if timing.interval else "point", at=float(timing.start)))
            if timing.interval and lo < timing.end < hi:
                boundaries.append(Boundary(kind="end", at=float(timing.end)))
            if not boundaries:
                continue
            whole = timing.interval and len(boundaries) == 2
            between_links.append(BetweenLink(previous_step_id=p.id, step_id=s.id, event_id=e.id, boundaries=boundaries, whole_interval=whole))
            gap = f"Between the observed steps at {clock.step_text(p)} and {clock.step_text(s)}, {_lower(subject)}"
            start = timing.start_text + clock.unit
            end = timing.end_text + clock.unit
            if whole:
                what = f" is scheduled over [{timing.start_text}, {timing.end_text}){clock.unit}" if e.scheduled else f" runs over [{timing.start_text}, {timing.end_text}){clock.unit}"
                where = "no observed step falls inside it"
            elif boundaries[0].kind == "point":
                what = f" is scheduled at {start}" if e.scheduled else f" occurs at {start}"
                where = "no step is observed at that time"
            elif boundaries[0].kind == "start":
                what = f" is scheduled to start at {start}" if e.scheduled else f" starts at {start}"
                where = "no step is observed at that time"
            else:
                what = f" is scheduled to end at {end}" if e.scheduled else f" ends at {end}"
                where = "no step is observed at that time"
            units[s.id].claims.append(Claim.make("between_steps", f"{gap}{what}; {where}.", [f"step:{p.id}", skey, ekey]))
    return EpisodeLanguage(
        episode_id=ep.id,
        time_model=ep.time_model.value,
        summary=summary,
        units=list(units.values()),
        step_links=step_links,
        between_links=between_links,
    )


def _schedule_claim(clock: _Clock, subject: str, ekey: str, scheduled: bool, timing: _Timing, rel) -> Claim:
    inside = [s for s, r in rel if r in ("during", "at")]
    kinds = {r for _, r in rel}
    first, last = rel[0][0], rel[-1][0]
    if inside:
        if timing.interval:
            verb = "is scheduled active" if scheduled else "is in progress"
        else:
            verb = "falls"
        text = f"{subject} {verb} {_stretch(clock, inside, len(rel))}" + (f"; {TIMING_CAVEAT}." if scheduled else ".")
        steps = [inside[0]] if len(inside) == 1 else [inside[0], inside[-1]]
    elif kinds == {"before"}:
        if timing.interval:
            text = f"{subject} starts after the last observed step ({clock.step_text(last)}); no observed step falls inside it."
        else:
            text = f"{subject} falls after the last observed step ({clock.step_text(last)})."
        steps = [last]
    elif kinds == {"after"}:
        if timing.interval:
            text = f"{subject} ended before the first observed step ({clock.step_text(first)}); this does not show that its effects had ended."
        else:
            text = f"{subject} fell before the first observed step ({clock.step_text(first)})."
        steps = [first]
    else:
        lo = max((s for s, r in rel if r == "before"), key=clock.position)
        hi = min((s for s, r in rel if r == "after"), key=clock.position)
        inside_text = "no observed step falls inside it" if timing.interval else "no step is observed at that time"
        text = f"{subject} falls between the observed steps at {clock.step_text(lo)} and {clock.step_text(hi)}; {inside_text}."
        steps = [lo, hi]
    return Claim.make("event_schedule", text, [ekey, *(f"step:{s.id}" for s in steps)])


# ---------------------------------------------------------------------------- order-only

_RELATION_TEXT = {
    TemporalRelation.BEFORE: "{a} occurs before {b}",
    TemporalRelation.OVERLAP: "{a} overlaps with {b}",
    TemporalRelation.CONCURRENT: "{a} and {b} are concurrent",
    TemporalRelation.UNRELATED: "{a} and {b} are annotated as having no temporal relation",
}
_PROVENANCE_PREFIX = {Provenance.GOLD: "", Provenance.DERIVED: "Derived link: ", Provenance.PREDICTED: "Predicted link: "}


def _ordinal(ep: Episode, names: dict[str, str], vocabulary: dict[str, str]) -> EpisodeLanguage:
    layout = ordinal_layout(ep)
    units = [UnitLanguage(unit_id=uid) for uid, _ in layout.units]
    unit_of = {e: i for i, (_, ids) in enumerate(layout.units) for e in ids}
    summary: list[Claim] = []

    def place(claim: Claim, *event_ids: str) -> None:
        where = [unit_of[e] for e in event_ids if e in unit_of]
        if len(where) == len(event_ids):
            units[max(where)].claims.append(claim)  # where every event it names has appeared
        else:
            summary.append(claim)

    relation_keys = [f"relation:{relation_key(r)}" for r in ep.relations]
    if not layout.ordered:
        if layout.problem:
            text = f"The relations do not give one consistent order ({layout.problem}); the events are listed without implying a sequence."
            summary.append(Claim.make("order_note", text, relation_keys))
        elif ep.events:
            text = "No temporal relation is given; the events are listed without implying a sequence."
            summary.append(Claim.make("order_note", text, [f"event:{e.id}" for e in ep.events]))
    bare = [r for r in ep.relations if not r.evidence]
    if bare:
        text = f"{len(bare)} of {len(ep.relations)} order statements rest on the source's annotations alone, with no linked passage of text."
        summary.append(Claim.make("order_note", text, [f"relation:{relation_key(r)}" for r in bare]))

    for e in ep.events:
        place(Claim.make("event_description", _description(e, names[e.id], None, vocabulary), [f"event:{e.id}"]), e.id)
    pairs: dict[frozenset, list] = defaultdict(list)
    for r in ep.relations:
        pairs[frozenset((r.source_id, r.target_id))].append(r)
        text = _PROVENANCE_PREFIX[r.provenance] + _RELATION_TEXT[r.relation].format(a=names.get(r.source_id, r.source_id), b=names.get(r.target_id, r.target_id))
        text += f" (source label: {r.label})."
        place(Claim.make("relation", text, [f"relation:{relation_key(r)}"]), r.source_id, r.target_id)
    for rels in pairs.values():
        kinds = sorted({r.relation.value for r in rels})
        if len(kinds) < 2:
            continue
        first = rels[0]
        a, b = names.get(first.source_id, first.source_id), names.get(first.target_id, first.target_id)
        text = f"The source gives {a} and {b} more than one relation ({', '.join(kinds)}); neither is preferred here."
        place(Claim.make("relation_conflict", text, [f"relation:{relation_key(r)}" for r in rels]), first.source_id, first.target_id)
    return EpisodeLanguage(episode_id=ep.id, time_model=ep.time_model.value, summary=summary, units=units)


# ---------------------------------------------------------------------------- composition


def compose(language: EpisodeLanguage, description: EpisodeDescription | None = None, set_id: str | None = None) -> ComposedEpisode:
    """One episode's annotation: the model's accepted sentence per unit, then the deterministic claims.

    Rejected or skipped descriptions contribute nothing; the deterministic claims stand alone."""
    status = None if set_id is None else (description.status if description else "missing")
    model_summary: Sentence | None = None
    model_units: dict[str, Sentence] = {}
    if description is not None and description.status == "accepted" and description.output is not None:
        model_summary = description.output.summary
        model_units = {u.unit_id: u for u in description.output.units}
    unknown = set(model_units) - {u.unit_id for u in language.units}
    if unknown:
        raise LanguageMismatch(f"description units {sorted(unknown)} are not units of episode {language.episode_id}")

    def sentence(unit_id: str | None, model: Sentence | None, claims: list[Claim]) -> ComposedSentence | None:
        parts = [ComposedClaim(kind="description", origin="model", text=model.text.strip(), bindings=model.bindings)] if model else []
        parts += [ComposedClaim(kind=c.kind, origin="deterministic", text=c.text, bindings=c.bindings) for c in claims]
        if not parts:
            return None
        return ComposedSentence(unit_id=unit_id, text=" ".join(p.text for p in parts), claims=parts)

    units = [s for u in language.units if (s := sentence(u.unit_id, model_units.get(u.unit_id), u.claims))]
    return ComposedEpisode(
        episode_id=language.episode_id,
        description_set=set_id,
        description_status=status,
        summary=sentence(None, model_summary, language.summary),
        units=units,
    )
