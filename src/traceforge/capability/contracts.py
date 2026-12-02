"""Evidence contracts for the five QA families, written once for every domain.

Generalises SimPhysQA's Table 3. Each family is a list of named requirements
evaluated per episode against the trace format only (no domain names here):

* REQUIRED -- the episode cannot host an item of this family without it.
* QUALITY  -- items can be built, but their answers are weaker than the
              family's contract asks (e.g. checkable only against annotator
              labels, not the source material). Failing one makes the family
              "supported with caveats".

Every requirement carries ``unlock``: what data would make it pass. That text
is what the user reads at Gate 2.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from statistics import median
from typing import Any

from traceforge.trace.model import (
    Episode,
    EventRole,
    Observation,
    Provenance,
    TemporalRelation,
    TimeModel,
    TraceDataset,
)
from traceforge.trace.timeline import (
    NoConsistentOrder,
    cut_points,
    declared_cutoff,
    event_onset,
    event_order,
    horizon,
    step_positions,
    time_unit,
)


class Family(StrEnum):
    DIRECT = "direct"
    PREDICTIVE = "predictive"
    COUNTERFACTUAL = "counterfactual"
    EXPLANATION = "explanation"
    CLARIFICATION = "clarification"


class Kind(StrEnum):
    REQUIRED = "required"
    QUALITY = "quality"


@dataclass(frozen=True)
class Check:
    passed: bool
    detail: str = ""
    caveat: str | None = None  # true but limiting, shown even when the check passes


@dataclass(frozen=True)
class Requirement:
    id: str
    kind: Kind
    description: str
    unlock: str
    test: Callable[[Episode, Context], Check]


# --------------------------------------------------------------------------- context


@dataclass
class PairCheck:
    """One declared alternative of a base episode, checked against the base."""

    variant_id: str
    is_intervention: bool
    onset: float | None
    after_cutoff: bool
    prefix_identical: bool
    prefix_compared: int
    variant_has_future: bool
    variant_horizon: float | None
    base_horizon: float | None
    first_difference: str | None = None  # the first reading, in time, where base and alternative part before the onset

    @property
    def qualifies(self) -> bool:
        return self.is_intervention and self.after_cutoff and self.prefix_identical and self.variant_has_future


@dataclass
class Context:
    """Dataset-wide indexes the per-episode tests need."""

    dataset: TraceDataset
    _pairs: dict[str, list[PairCheck]] = field(default_factory=dict)

    @cached_property
    def episodes(self) -> dict[str, Episode]:
        return {e.id: e for e in self.dataset.episodes}

    @cached_property
    def variants_of(self) -> dict[str, list[Episode]]:
        out: dict[str, list[Episode]] = defaultdict(list)
        for ep in self.dataset.episodes:
            if ep.variant_of:
                out[ep.variant_of.of_episode_id].append(ep)
        return out

    @cached_property
    def reserved(self) -> set[str]:
        """Alternative runs are private evidence for their base, not episodes of their own."""
        return {e.id for e in self.dataset.episodes if e.variant_of}

    @cached_property
    def pattern_episodes(self) -> dict[tuple[str, str, str], set[str]]:
        """(source type, target type, relation) -> episodes containing that relation."""
        out: dict[tuple[str, str, str], set[str]] = defaultdict(set)
        for ep in self.dataset.episodes:
            if ep.id in self.reserved:
                continue
            types = {e.id: e.type for e in ep.events}
            for r in ep.relations:
                if r.provenance is not Provenance.PREDICTED and r.source_id in types and r.target_id in types:
                    out[(types[r.source_id], types[r.target_id], r.relation.value)].add(ep.id)
        return out

    @cached_property
    def successor_types(self) -> dict[str, dict[str, frozenset[str]]]:
        """event type -> episode -> types that event is 'before' in that episode."""
        out: dict[str, dict[str, frozenset[str]]] = defaultdict(dict)
        for ep in self.dataset.episodes:
            if ep.id in self.reserved:
                continue
            types = {e.id: e.type for e in ep.events}
            succ: dict[str, set[str]] = defaultdict(set)
            for r in ep.relations:
                if r.relation is TemporalRelation.BEFORE and r.source_id in types and r.target_id in types:
                    succ[types[r.source_id]].add(types[r.target_id])
            for t in set(types.values()):
                out[t][ep.id] = frozenset(succ.get(t, ()))
        return out

    def pairs(self, ep: Episode) -> list[PairCheck]:
        if ep.id not in self._pairs:
            self._pairs[ep.id] = [self._check_pair(ep, v) for v in self.variants_of.get(ep.id, [])]
        return self._pairs[ep.id]

    def _check_pair(self, base: Episode, variant: Episode) -> PairCheck:
        event = next((e for e in base.events if e.id == variant.variant_of.omitted_intervention_id), None)
        onset = event_onset(base, event) if event else None
        cutoff = declared_cutoff(base)
        base_obs, var_obs = _readings(base), _readings(variant)
        if onset is None:
            prefix = []
        else:
            # strictly before the onset: a reading at the intervention's own instant may already show its effect
            prefix = [k for k in base_obs.keys() & var_obs.keys() if k[0] is None or k[0] < onset]
        identical = bool(prefix) and all(base_obs[k] == var_obs[k] for k in prefix)
        differs = sorted((k for k in prefix if base_obs[k] != var_obs[k]), key=lambda k: (k[0] is not None, k[0] or 0.0, k[1], k[2]))
        first = None
        if differs:
            t, entity, quantity = differs[0]
            when = "a fixed property" if t is None else f"{t:g} {time_unit(base) or ''}".strip()
            first = f"{entity} {quantity} at {when}: {_shown(base_obs[differs[0]])} in the base, {_shown(var_obs[differs[0]])} in the alternative"
        future = onset is not None and any(k[0] is not None and k[0] > onset for k in var_obs)
        return PairCheck(
            variant_id=variant.id,
            is_intervention=event is not None and event.role is EventRole.INTERVENTION,
            onset=onset,
            after_cutoff=onset is not None and (cutoff is None or onset > cutoff),
            prefix_identical=identical,
            prefix_compared=len(prefix),
            first_difference=first,
            variant_has_future=future,
            variant_horizon=horizon(variant),
            base_horizon=horizon(base),
        )


# --------------------------------------------------------------------------- helpers


def _working_cutoff(ep: Episode) -> float | None:
    """Declared cutoff, else the median step position (what TraceForge would pick)."""
    declared = declared_cutoff(ep)
    if declared is not None:
        return declared
    keys = sorted(step_positions(ep).values())
    return median(keys) if len(keys) >= 2 else None


def _hashable(value: Any) -> Any:
    return json.dumps(value) if isinstance(value, list) else value


def _shown(value: Any) -> str:
    v = list(value) if isinstance(value, tuple) else value
    return json.dumps(v)[:60] if not isinstance(v, str) else repr(v)[:60]


def _readings(ep: Episode) -> dict[tuple[Any, str, str], Any]:
    """(time position or None for static, entity, quantity) -> value."""
    keys = step_positions(ep)
    return {
        (keys.get(o.step_id) if o.step_id else None, o.entity_id, o.quantity): _hashable(o.value)
        for o in ep.observations
        if o.provenance is not Provenance.PREDICTED
    }


def _answer_facts(ep: Episode) -> list[Any]:
    """Facts an answer could be checked against: observed or realised, not model guesses.
    Scheduled controls and interventions are given inputs, not answers."""
    facts = [*ep.observations, *(e for e in ep.events if not e.scheduled), *ep.relations, *ep.outcomes]
    return [f for f in facts if f.provenance is not Provenance.PREDICTED]


def _before_edges(ep: Episode) -> list:
    return [r for r in ep.relations if r.relation is TemporalRelation.BEFORE and r.source_id != r.target_id]


def _future_facts(ep: Episode) -> list[Any]:
    if ep.time_model is TimeModel.ORDINAL:
        targets = {r.target_id for r in _before_edges(ep)}
        return [e for e in ep.events if e.id in targets]
    cut = _working_cutoff(ep)
    keys = step_positions(ep)
    future = [
        o
        for o in ep.observations
        if o.step_id and cut is not None and keys.get(o.step_id, cut) > cut and o.provenance is not Provenance.PREDICTED
    ]
    if ep.time_model is TimeModel.TIMESTAMPED and cut is not None:
        # an event log's future is also the events that begin after the cutoff ("which events begin next")
        future += [
            e
            for e in ep.events
            if not e.scheduled and e.provenance is not Provenance.PREDICTED and (t := event_onset(ep, e)) is not None and t > cut
        ]
    return future


# --------------------------------------------------------------------------- requirement tests


def _askable(fact) -> bool:
    """A fact a question can be scored on. Text readings are not (yet): the item builders ask about
    numbers, vectors and flags, so a record whose only facts are text readings yields no items."""
    return not (isinstance(fact, Observation) and isinstance(fact.value, str))


def _has_facts(ep: Episode, ctx: Context) -> Check:
    facts = _answer_facts(ep)
    n = len(facts)
    if n and not any(_askable(f) for f in facts):
        return Check(False, f"its {n} readings are all text, which questions cannot be scored on")
    return Check(n > 0, f"{n} readable facts" if n else "no observed or realised facts")


def _bound_to_source(ep: Episode, ctx: Context) -> Check:
    facts = _answer_facts(ep)
    unbound = [f for f in facts if not f.evidence]
    if not unbound:
        return Check(True, f"all {len(facts)} facts point into the source material")
    return Check(
        False,
        f"{len(unbound)} of {len(facts)} facts have a label origin but no evidence in the source material, "
        "so answers can be checked against the labels only",
    )


def _linked_only(fact) -> bool:
    """The fact points into the source only through TraceForge's evidence links."""
    return bool(fact.evidence) and all(p.provenance is Provenance.DERIVED for p in fact.evidence)


def _not_derived(ep: Episode, ctx: Context) -> Check:
    facts = _answer_facts(ep)
    derived = [f for f in facts if f.provenance is Provenance.DERIVED]
    linked = [f for f in facts if f.provenance is not Provenance.DERIVED and _linked_only(f)]
    if not derived and not linked:
        return Check(True)
    parts = [f"{len(derived)} facts were derived by TraceForge"] if derived else []
    if linked:
        parts.append(f"{len(linked)} facts are tied to the source only by TraceForge's evidence links")
    return Check(False, "; ".join(parts) + ", and have not passed expert audit")


def _consistent_order(ep: Episode, ctx: Context) -> Check:
    if ep.time_model is not TimeModel.ORDINAL:
        return Check(len(ep.steps) >= 2, f"{len(ep.steps)} time steps")
    if not _before_edges(ep):
        return Check(False, "no 'before' relations, so nothing orders the events")
    try:
        event_order(ep)  # the same order the freeze will cut
    except NoConsistentOrder as exc:
        return Check(False, f"no single time order: {exc}")
    return Check(
        True,
        f"{len(_before_edges(ep))} 'before' relations with no cycle",
        caveat="only a partial order is known, so a predictive answer is the set of events that may come next",
    )


def _sealable_future(ep: Episode, ctx: Context) -> Check:
    if ep.time_model is TimeModel.ORDINAL:
        order, _, edges = event_order(ep)  # consistent-order passed before this runs
        if not cut_points(order, edges):
            return Check(False, "no cut leaves a 'before' link from the public part into the future")
    future = _future_facts(ep)
    if not future:
        return Check(False, "no facts lie after any usable cutoff")
    if not any(_askable(f) for f in future):
        return Check(False, f"the {len(future)} facts after the cutoff are all text readings, which questions cannot be scored on")
    caveat = None
    if ep.time_model is not TimeModel.ORDINAL and declared_cutoff(ep) is None:
        caveat = "the source declares no observation cutoff; TraceForge picks one"
    return Check(True, f"{len(future)} facts after the cutoff can be sealed as private truth", caveat=caveat)


def _future_withholdable(ep: Episode, ctx: Context) -> Check:
    texts = [sid for sid in ep.source_ids if ctx.dataset.sources.get(sid) and ctx.dataset.sources[sid].text is not None]
    if not texts:
        return Check(True, "no narrative text that could reveal the future")
    future = _future_facts(ep)
    unspanned = [f for f in future if not any(p.kind == "text_span" for p in f.evidence)]
    if not unspanned:
        linked = [f for f in future if not any(p.kind == "text_span" and p.provenance is Provenance.GOLD for p in f.evidence)]
        caveat = (
            "the text is cut where TraceForge's evidence links first mention a held-back fact; a mention the links "
            "miss would show part of the future, so reviewers check the cut at Gate 3"
            if linked
            else None
        )
        return Check(True, "every future fact has a text span, so the text can be cut at the cutoff", caveat=caveat)
    return Check(
        False,
        f"the episode's text tells the whole sequence and {len(unspanned)} of {len(future)} future facts have no "
        "span marking where, so the text cannot be cut at the cutoff and items must leave it out",
    )


def _matched_alternative(ep: Episode, ctx: Context) -> Check:
    n = len(ctx.variants_of.get(ep.id, []))
    return Check(n > 0, f"{n} declared alternative runs" if n else "no alternative run is declared for this episode")


def _intervention_after_cutoff(ep: Episode, ctx: Context) -> Check:
    ok = [p for p in ctx.pairs(ep) if p.is_intervention and p.after_cutoff]
    if ok:
        return Check(True, f"{len(ok)} alternatives omit an intervention that starts after the observed window")
    return Check(False, "no alternative omits an intervention starting after the observed window")


def _prefix_matches(ep: Episode, ctx: Context) -> Check:
    good = [p for p in ctx.pairs(ep) if p.qualifies]
    if not good:
        bad = ctx.pairs(ep)
        why = (
            f"{bad[0].variant_id}: " + (
                f"prefix differs (first: {bad[0].first_difference})" if bad[0].first_difference
                else "no reading before the onset to compare" if not bad[0].prefix_identical else "no states after onset"
            )
            if bad
            else "no alternatives"
        )
        return Check(False, f"no alternative matches its base before the intervention ({why})")
    caveat = None
    short = [p for p in good if p.variant_horizon is not None and p.base_horizon and p.variant_horizon < p.base_horizon]
    if short:
        h = f"{min(p.variant_horizon for p in short):g} {time_unit(ep) or ''}".strip()
        caveat = f"alternative runs stop at {h} while their base runs further; counterfactual targets must be at or before {h}"
    compared = sum(p.prefix_compared for p in good)
    return Check(True, f"{len(good)} matched alternatives, {compared} readings identical before the intervention", caveat)


def _supplied_comparison(ep: Episode, ctx: Context) -> Check:
    if any(p.qualifies for p in ctx.pairs(ep)):
        return Check(True, "a matched alternative supplies a controlled comparison")
    shared = _shared_patterns(ep, ctx)
    if shared:
        return Check(
            True,
            f"{shared} relations also occur in other episodes",
            caveat="comparisons are between independently recorded episodes that share a pattern; "
            "answers can say what is shared and what differs, not why",
        )
    return Check(False, "nothing to compare: no matched alternative and no pattern shared with another episode")


def _controlled_comparison(ep: Episode, ctx: Context) -> Check:
    if any(p.qualifies for p in ctx.pairs(ep)):
        return Check(True)
    return Check(False, "only pattern comparisons across episodes are available, with no controlled difference")


def _shared_patterns(ep: Episode, ctx: Context) -> int:
    types = {e.id: e.type for e in ep.events}
    keys = {
        (types[r.source_id], types[r.target_id], r.relation.value)
        for r in ep.relations
        if r.source_id in types and r.target_id in types and r.provenance is not Provenance.PREDICTED
    }
    return sum(1 for k in keys if len(ctx.pattern_episodes.get(k, ())) > 1)


def _ambiguous_selector(ep: Episode, ctx: Context) -> Check:
    kinds = []
    by_step: dict[tuple, set] = defaultdict(set)
    by_series: dict[tuple, set] = defaultdict(set)
    entities_at: dict[tuple, set] = defaultdict(set)
    for o in ep.observations:
        if o.step_id is None or o.provenance is Provenance.PREDICTED:
            continue
        v = _hashable(o.value)
        by_step[(o.step_id, o.quantity, o.unit)].add(v)
        entities_at[(o.step_id, o.quantity, o.unit)].add(o.entity_id)
        by_series[(o.entity_id, o.quantity)].add(v)
    if any(len(entities_at[k]) > 1 and len(vals) > 1 for k, vals in by_step.items()):
        kinds.append("entity")
    if any(len(vals) > 1 for vals in by_series.values()):
        kinds.append("time")
    for t in {e.type for e in ep.events}:
        mine = ctx.successor_types.get(t, {}).get(ep.id)
        if mine and any(other != mine for eid, other in ctx.successor_types[t].items() if eid != ep.id):
            kinds.append("episode")
            break
    if kinds:
        return Check(True, "a question can withhold which " + " / ".join(kinds) + " it means")
    return Check(False, "no selector has two completions with different answers")


# --------------------------------------------------------------------------- contracts


def _req(id: str, kind: Kind, description: str, unlock: str, test) -> Requirement:
    return Requirement(id, kind, description, unlock, test)


_BOUND = _req(
    "answers-bound-to-source",
    Kind.QUALITY,
    "Answers can be checked against the source material itself, not only against labels",
    "Link each fact to the place in the source that shows it (the evidence-linking stage), then audit the links",
    _bound_to_source,
)
_AUDITED = _req(
    "facts-not-derived",
    Kind.QUALITY,
    "Answer facts come from the source or its annotators, not from TraceForge's own extraction",
    "Pass the derived facts through expert review at Gate 3",
    _not_derived,
)

CONTRACTS: dict[Family, tuple[Requirement, ...]] = {
    Family.DIRECT: (
        _req(
            "has-readable-facts",
            Kind.REQUIRED,
            "The record contains observed or realised facts a question can read out",
            "Observations, realised events or relations recorded by the source",
            _has_facts,
        ),
        _BOUND,
        _AUDITED,
    ),
    Family.PREDICTIVE: (
        _req(
            "consistent-order",
            Kind.REQUIRED,
            "Events or states have one consistent order in time",
            "Timestamps, or 'before' relations between individual occurrences so that no cycle remains",
            _consistent_order,
        ),
        _req(
            "sealable-future",
            Kind.REQUIRED,
            "Facts after a cutoff exist and can be held back as private truth",
            "Records that continue past the observed window",
            _sealable_future,
        ),
        _req(
            "future-withholdable-from-text",
            Kind.QUALITY,
            "Any narrative text can be cut at the cutoff so it does not reveal the answer",
            "Text spans for each future fact, so the narrative can be truncated at the cutoff",
            _future_withholdable,
        ),
        _BOUND,
        _AUDITED,
    ),
    Family.COUNTERFACTUAL: (
        _req(
            "matched-alternative",
            Kind.REQUIRED,
            "A separate run of the same scenario is declared as this episode's alternative",
            "A re-run that omits exactly one scheduled intervention with everything else fixed, declared as variant_of",
            _matched_alternative,
        ),
        _req(
            "intervention-after-cutoff",
            Kind.REQUIRED,
            "The omitted change is a scheduled intervention that starts after the observed window",
            "Alternatives that omit an intervention scheduled after the observation cutoff",
            _intervention_after_cutoff,
        ),
        _req(
            "prefix-matches",
            Kind.REQUIRED,
            "Base and alternative agree on every reading before the intervention, and the alternative continues past it",
            "Alternatives replayed exactly from the same initial conditions and settings",
            _prefix_matches,
        ),
        _BOUND,
        _AUDITED,
    ),
    Family.EXPLANATION: (
        _req(
            "supplied-comparison",
            Kind.REQUIRED,
            "A comparison with known provenance can be supplied with the question",
            "Matched alternative runs, or the same relation between the same event types recorded in two episodes",
            _supplied_comparison,
        ),
        _req(
            "controlled-comparison",
            Kind.QUALITY,
            "The comparison differs in one known, controlled factor",
            "Matched alternative runs that omit one intervention",
            _controlled_comparison,
        ),
        _BOUND,
        _AUDITED,
    ),
    Family.CLARIFICATION: (
        _req(
            "ambiguous-selector",
            Kind.REQUIRED,
            "A question can withhold one selector (which entity, time or episode) so that two completions "
            "fit everything visible yet have different answers",
            "Several entities measured together, quantities that change over time, or event types shared across episodes",
            _ambiguous_selector,
        ),
        _BOUND,
        _AUDITED,
    ),
}


def requirement(family: Family, requirement_id: str) -> Requirement:
    return next(r for r in CONTRACTS[family] if r.id == requirement_id)


def episode_quality(family: Family, ep: Episode, ctx: Context) -> tuple[bool, list[str], list[str]]:
    """For one episode, as the report decides it: (eligible, failed quality requirement ids, caveats).
    Required requirements stop at the first failure; quality ones run only on eligible episodes."""
    checks = []
    for req in (r for r in CONTRACTS[family] if r.kind is Kind.REQUIRED):
        checks.append(req.test(ep, ctx))
        if not checks[-1].passed:
            return False, [], []
    weak = []
    for req in (r for r in CONTRACTS[family] if r.kind is Kind.QUALITY):
        check = req.test(ep, ctx)
        checks.append(check)
        if not check.passed:
            weak.append(req.id)
    return True, weak, list(dict.fromkeys(c.caveat for c in checks if c.caveat))


def contract_spec() -> list[dict[str, str]]:
    """The contracts as plain data, for the UI, the paper and the datasheet."""
    return [
        {"family": f.value, "id": r.id, "kind": r.kind.value, "description": r.description, "unlock": r.unlock}
        for f, reqs in CONTRACTS.items()
        for r in reqs
    ]
