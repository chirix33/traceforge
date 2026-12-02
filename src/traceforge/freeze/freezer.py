"""Stage 3: freeze splits and cutoffs for the Gate 2 approval, and seal the private truth.

Runs before any LLM sees the data. Deterministic: the same data, edits,
approval and options always give the same plan and seal.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from traceforge.capability.contracts import Context, Family, requirement
from traceforge.freeze.boundary import NoCutoff, choose_cutoff, fact_index, facts_digest, partition, public_view, text_policies
from traceforge.freeze.models import (
    Cutoff,
    CutoffRule,
    EpisodeFreeze,
    FamilyFreeze,
    FreezeOptions,
    FreezePlan,
    PairFreeze,
    PrivateSeal,
    PublicView,
    SealedEpisode,
)
from traceforge.trace.model import Episode, Provenance, TraceDataset
from traceforge.trace.timeline import time_unit

if TYPE_CHECKING:  # the run package imports this module; avoid the cycle
    from traceforge.run.models import Gate2Decision

NEEDS_FUTURE = (Family.PREDICTIVE, Family.COUNTERFACTUAL)
SAME_EPISODE_NOTE = (
    "No item shows another item's answer, but a reading one item shows (an explanation's supplied readings) "
    "may lie close to another item's held-back answer: do not show items of different families built on the "
    "same episode to a model in one context."
)
# Plans frozen before items checked that no item shows another's answer carry this wording instead.
EARLIER_SAME_EPISODE_NOTES = (
    "Explanation items disclose supplied readings that predictive and counterfactual items hold back: "
    "do not show items of different families built on the same episode to a model in one context.",
)
USAGE_NOTES = [
    "Every item inherits its episode's split; never place items of one episode in different splits.",
    SAME_EPISODE_NOTE,
    "Only the public view of an episode may be given to an LLM; the private seal is for item builders and scoring.",
]


class FreezeError(RuntimeError):
    pass


class SealBroken(RuntimeError):
    """Private truth or the public boundary no longer matches what was frozen."""


def freeze(
    dataset: TraceDataset, decision: Gate2Decision, gate2_digest: str, options: FreezeOptions | None = None
) -> tuple[FreezePlan, PrivateSeal]:
    options = options or FreezeOptions()
    ctx = Context(dataset)
    episodes = {e.id: e for e in dataset.episodes}
    approved = {a.family: [eid for eid in a.eligible_episode_ids] for a in decision.approved}
    hosted = sorted({eid for ids in approved.values() for eid in ids})
    missing = [eid for eid in hosted if eid not in episodes]
    if missing:
        raise FreezeError(f"approved episodes are not in the data: {missing[:5]}")

    pairs = {eid: [pair_freeze(eid, p, episodes) for p in ctx.pairs(episodes[eid]) if p.qualifies] for eid in hosted}
    needs_future = {eid for f in NEEDS_FUTURE for eid in approved.get(f, [])}

    frozen: dict[str, EpisodeFreeze] = {}
    views: dict[str, PublicView] = {}
    private: dict[str, set[str]] = {}
    cut_failures: dict[str, str] = {}
    for eid in hosted:
        ep = episodes[eid]
        cutoff = Cutoff(rule=CutoffRule.NONE)
        if eid in needs_future:
            onsets = [p.onset for p in pairs[eid]] if eid in approved.get(Family.COUNTERFACTUAL, []) else []
            try:
                cutoff = choose_cutoff(ep, before=min(onsets) if onsets else None)
            except NoCutoff as exc:
                cut_failures[eid] = str(exc)
        public, hidden = partition(ep, cutoff)
        policies = text_policies(ep, dataset.sources, hidden)
        view = public_view(ep, public, policies, dataset.sources)
        _check_no_leak(ep, view, public, hidden)
        split, origin = _split(ep, options)
        frozen[eid] = EpisodeFreeze(
            episode_id=eid,
            split=split,
            split_origin=origin,
            cutoff=cutoff,
            texts=policies,
            public_facts=len(public),
            private_facts=len(hidden),
            public_digest=facts_digest(ep, public),
            private_digest=facts_digest(ep, hidden),
        )
        views[eid], private[eid] = view, hidden

    reserved = {v.id: base for base in hosted for v in ctx.variants_of.get(base, [])}
    public_ds = TraceDataset(
        dataset_id=dataset.dataset_id,
        domain=dataset.domain,
        adapter=dataset.adapter,
        episodes=[views[e].episode for e in hosted],
    )
    pctx = Context(public_ds)
    families = [
        _recheck(family, ids, episodes, frozen, views, private, pairs, cut_failures, pctx) for family, ids in approved.items()
    ]
    sealed = [
        SealedEpisode(episode_id=eid, private_keys=sorted(private[eid]), digest=frozen[eid].private_digest) for eid in hosted
    ]
    for alt in sorted(reserved):
        keys = sorted(fact_index(episodes[alt]))
        sealed.append(SealedEpisode(episode_id=alt, private_keys=keys, digest=facts_digest(episodes[alt], keys)))
    seal = _seal_digest(sealed)

    notes = list(USAGE_NOTES)
    for alt, base in reserved.items():
        if episodes[alt].split not in (None, frozen[base].split):
            notes.append(f"alternative {alt} declared split {episodes[alt].split!r}; it follows its base into {frozen[base].split!r}")

    plan = FreezePlan(
        dataset_id=dataset.dataset_id,
        source_digest=decision.source_digest,
        mapping_digest=decision.mapping_digest,
        report_digest=decision.report_digest,
        gate2_digest=gate2_digest,
        options=options,
        episodes=[frozen[e] for e in hosted],
        reserved=reserved,
        families=families,
        seal=seal,
        usage_notes=notes,
    )
    return plan, PrivateSeal(seal=seal, episodes=sealed)


def public_views(dataset: TraceDataset, plan: FreezePlan) -> dict[str, PublicView]:
    """Rebuild the public views from the frozen cutoffs, refusing if the boundary drifted."""
    episodes = {e.id: e for e in dataset.episodes}
    views, problems = {}, []
    for fe in plan.episodes:
        ep = episodes.get(fe.episode_id)
        if ep is None:
            problems.append(f"{fe.episode_id}: missing from the data")
            continue
        public, hidden = partition(ep, fe.cutoff)
        if facts_digest(ep, public) != fe.public_digest:
            problems.append(f"{fe.episode_id}: public facts differ from the frozen boundary")
            continue
        views[fe.episode_id] = public_view(ep, public, text_policies(ep, dataset.sources, hidden), dataset.sources)
    if problems:
        raise SealBroken("; ".join(problems[:5]))
    return views


def verify_seal(dataset: TraceDataset, plan: FreezePlan, seal: PrivateSeal) -> None:
    """Check that every private fact is still exactly what was sealed."""
    episodes = {e.id: e for e in dataset.episodes}
    problems = []
    if _seal_digest(seal.episodes) != seal.seal or seal.seal != plan.seal:
        problems.append("the seal record does not match the plan")
    for part in seal.episodes:
        ep = episodes.get(part.episode_id)
        if ep is None:
            problems.append(f"{part.episode_id}: missing from the data")
        elif set(part.private_keys) - set(fact_index(ep)):
            problems.append(f"{part.episode_id}: sealed facts no longer exist")
        elif facts_digest(ep, part.private_keys) != part.digest:
            problems.append(f"{part.episode_id}: private facts changed since the freeze")
    if problems:
        raise SealBroken("; ".join(problems[:5]))


# ---------------------------------------------------------------------------- helpers


def pair_freeze(base_id: str, p, episodes: dict[str, Episode]) -> PairFreeze:
    """A qualifying matched alternative of ``base_id``, as the freeze records it."""
    return PairFreeze(
        base_id=base_id,
        alternative_id=p.variant_id,
        omitted_intervention_id=episodes[p.variant_id].variant_of.omitted_intervention_id,
        onset=p.onset,
        latest_target=min(h for h in (p.variant_horizon, p.base_horizon) if h is not None),
        time_unit=time_unit(episodes[base_id]),
    )


def _split(ep: Episode, options: FreezeOptions) -> tuple[str, str]:
    if ep.split:
        return ep.split, "source"
    draw = int(hashlib.sha256(f"{options.seed}:{ep.id}".encode()).hexdigest(), 16) / 2**256
    total = 0.0
    for name, ratio in options.split_ratios.items():
        total += ratio
        if draw < total:
            return name, "assigned"
    return next(reversed(options.split_ratios)), "assigned"


def _answer_keys(keys: set[str], ep: Episode) -> list[str]:
    """Private facts an answer could be checked against (not steps, not model guesses, not schedules)."""
    index = fact_index(ep)
    out = []
    for k in keys:
        fact = index[k]
        if k.startswith("step:") or getattr(fact, "provenance", None) is Provenance.PREDICTED:
            continue
        if k.startswith("event:") and fact.scheduled:
            continue
        out.append(k)
    return out


def _recheck(family, ids, episodes, frozen, views, private, pairs, cut_failures, pctx: Context) -> FamilyFreeze:
    """Re-test an approved family on what is actually public after the cut."""
    kept, dropped, family_pairs = [], {}, []
    for eid in ids:
        ep, fe, view = episodes[eid], frozen[eid], views[eid].episode
        reason = None
        if family is Family.DIRECT:
            check = requirement(Family.DIRECT, "has-readable-facts").test(view, pctx)
            reason = None if check.passed else "no readable fact is public after the cut"
        elif family is Family.CLARIFICATION:
            check = requirement(Family.CLARIFICATION, "ambiguous-selector").test(view, pctx)
            reason = None if check.passed else "no ambiguous selector remains in the public view"
        elif family in NEEDS_FUTURE and eid in cut_failures:
            reason = f"no usable cutoff: {cut_failures[eid]}"
        elif family is Family.PREDICTIVE:
            if not _answer_keys(private[eid], ep):
                reason = "nothing answerable lies after the cut"
        elif family is Family.COUNTERFACTUAL:
            usable = [p for p in pairs[eid] if p.onset > fe.cutoff.position and p.latest_target > p.onset]
            if usable:
                family_pairs += usable
            else:
                reason = "no matched alternative starts after the cut and runs past its intervention"
        if reason:
            dropped[eid] = reason
        else:
            kept.append(eid)
    mode = None
    if family is Family.EXPLANATION:
        mode = "controlled" if all(pairs[e] for e in kept) else "pattern" if not any(pairs[e] for e in kept) else "mixed"
    return FamilyFreeze(family=family, episode_ids=kept, dropped=dropped, pairs=family_pairs, mode=mode)


def _check_no_leak(ep: Episode, view: PublicView, public: set[str], hidden: set[str]) -> None:
    """Internal invariants of the boundary; a failure here is a bug, not bad data."""
    shown = set(fact_index(view.episode))
    if public & hidden or public | hidden != set(fact_index(ep)):
        raise FreezeError(f"{ep.id}: public and private facts do not partition the episode")
    if shown != public:
        raise FreezeError(f"{ep.id}: the public view does not match the public partition")
    events = {e.id for e in view.episode.events}
    if any(r.source_id not in events or r.target_id not in events for r in view.episode.relations):
        raise FreezeError(f"{ep.id}: a public relation points at a private event")
    if view.episode.source_ids:
        raise FreezeError(f"{ep.id}: the public view exposes raw sources")


def _seal_digest(sealed: list[SealedEpisode]) -> str:
    lines = "".join(f"{s.episode_id}\0{s.digest}\n" for s in sorted(sealed, key=lambda s: s.episode_id))
    return hashlib.sha256(lines.encode()).hexdigest()
