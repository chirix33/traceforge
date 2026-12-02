"""Compare a plan-read dataset with a reference dataset (a hand-written adapter's output).

Used by the golden tests (hand plans must reproduce the adapters) and by the Stage 1
evaluation (how close an agent's plan gets). Facts are compared by content signatures, not
ids, because a plan may name things differently; episodes are aligned by id first, then by
shared steps, events and relations. "Up to renaming" re-scores after mapping each predicted
event type to the reference type cited at the same source cell or field.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any

from traceforge.capability import build_report
from traceforge.trace import validate_dataset
from traceforge.trace.model import Episode, Severity, TraceDataset

KINDS = ("steps", "observations", "events_core", "events_full", "relations", "outcomes", "entities")


def _steps(ep: Episode) -> dict[str, tuple]:
    return {s.id: (s.index, s.t, s.timestamp.isoformat() if s.timestamp else None) for s in ep.steps}


def signatures(ep: Episode) -> dict[str, Counter]:
    st = _steps(ep)
    ev_type = {e.id: e.type for e in ep.events}
    return {
        "steps": Counter(st.values()),
        "observations": Counter(
            (o.entity_id, o.quantity, json.dumps(o.value), o.unit, o.frame, st.get(o.step_id)) for o in ep.observations
        ),
        "events_core": Counter((e.type, e.role.value, e.t_start, e.t_end, e.scheduled) for e in ep.events),
        "events_full": Counter(
            (e.type, e.role.value, e.t_start, e.t_end, e.scheduled, e.label, tuple(e.entity_ids),
             tuple((p.name, json.dumps(p.value), p.unit, p.entity_id) for p in e.parameters))
            for e in ep.events
        ),
        "relations": Counter((ev_type.get(r.source_id), ev_type.get(r.target_id), r.relation.value, r.label) for r in ep.relations),
        "outcomes": Counter((o.name, json.dumps(o.value)) for o in ep.outcomes),
        "entities": Counter((x.id, x.kind) for x in ep.entities),
    }


def _pointer_paths(ep: Episode) -> dict[tuple, tuple]:
    st = _steps(ep)
    return {
        (o.entity_id, o.quantity, json.dumps(o.value), st.get(o.step_id)): tuple(p.path for p in o.evidence)
        for o in ep.observations
    }


def align(gold: TraceDataset, pred: TraceDataset) -> tuple[dict[str, str], dict[str, Episode], dict[str, Episode]]:
    """gold episode id -> pred episode id: same id first, then the best >50% signature overlap."""
    g = {e.id: e for e in gold.episodes}
    p = {e.id: e for e in pred.episodes}
    pairs = {k: k for k in g if k in p}
    left_p = {k for k in p if k not in pairs.values()}
    keys = ("steps", "events_core", "relations")
    for k in [k for k in g if k not in pairs]:
        sg = signatures(g[k])
        best, score = None, 0.0
        for q in sorted(left_p):
            sp = signatures(p[q])
            inter = sum((sg[x] & sp[x]).total() for x in keys)
            union = sum((sg[x] | sp[x]).total() for x in keys) or 1
            if inter / union > score:
                best, score = q, inter / union
        if best is not None and score > 0.5:
            pairs[k] = best
            left_p.discard(best)
    return pairs, g, p


def _ptr_key(fact: Any) -> tuple:
    ps = [x for x in [fact.origin, *fact.evidence] if x is not None]
    return tuple((x.source_id.split(":")[0], x.row, x.column, x.path) for x in ps[:1])


def renaming(gold_ep: Episode, pred_ep: Episode) -> dict[str, str]:
    """pred event type -> gold event type, voted by events citing the same source cell or field."""
    gk: dict[tuple, str] = {}
    for e in gold_ep.events:
        if _ptr_key(e):
            gk.setdefault(_ptr_key(e), e.type)
    votes: dict[str, Counter] = defaultdict(Counter)
    for e in pred_ep.events:
        k = _ptr_key(e)
        if k and k in gk:
            votes[e.type][gk[k]] += 1
    return {t: c.most_common(1)[0][0] for t, c in votes.items()}


def _renamed(ep: Episode, mapping: dict[str, str]) -> Episode:
    if not mapping:
        return ep
    ep = ep.model_copy(deep=True)
    ids: dict[str, str] = {}
    for e in ep.events:
        new = mapping.get(e.type, e.type)
        if e.id == e.type:
            ids[e.id] = new
            e.id = new
        e.type = new
    for r in ep.relations:
        r.source_id, r.target_id = ids.get(r.source_id, r.source_id), ids.get(r.target_id, r.target_id)
    return ep


def _prf(c: Counter) -> dict:
    pr = c["tp"] / c["pred"] if c["pred"] else (1.0 if not c["gold"] else 0.0)
    rc = c["tp"] / c["gold"] if c["gold"] else (1.0 if not c["pred"] else 0.0)
    return {"precision": round(pr, 4), "recall": round(rc, 4), "gold": c["gold"], "pred": c["pred"]}


def compare(gold: TraceDataset, pred: TraceDataset) -> dict:
    """Episodes, per-kind fact precision/recall, pointer agreement, errors and capability verdicts."""
    out = _compare(gold, pred, verdicts=True)
    pairs, g, _ = align(gold, pred)
    renamed, n = [], 0
    for e in pred.episodes:
        gk = next((k for k, v in pairs.items() if v == e.id), None)
        m = {a: b for a, b in renaming(g[gk], e).items() if a != b} if gk else {}
        n += bool(m)
        renamed.append(_renamed(e, m))
    out["facts_up_to_renaming"] = (
        _compare(gold, pred.model_copy(update={"episodes": renamed}), verdicts=False)["facts"] if n else out["facts"]
    )
    out["episodes_renamed"] = n
    return out


def _compare(gold: TraceDataset, pred: TraceDataset, verdicts: bool) -> dict:
    pairs, g, p = align(gold, pred)
    tot = {k: Counter() for k in KINDS}
    fields: Counter = Counter()
    ptr_same = ptr_total = 0
    for gk, pk in pairs.items():
        ge, pe = g[gk], p[pk]
        sg, sp = signatures(ge), signatures(pe)
        for kind in KINDS:
            tot[kind]["tp"] += (sg[kind] & sp[kind]).total()
            tot[kind]["gold"] += sg[kind].total()
            tot[kind]["pred"] += sp[kind].total()
        if not verdicts:
            continue
        gst, pst = _steps(ge), _steps(pe)
        fields["time_model"] += ge.time_model == pe.time_model
        fields["time_unit"] += ge.time_unit == pe.time_unit
        fields["split"] += ge.split == pe.split
        fields["cutoff"] += gst.get(ge.declared_cutoff_step_id) == pst.get(pe.declared_cutoff_step_id)
        gv = (pairs.get(ge.variant_of.of_episode_id), ge.variant_of.omitted_intervention_id) if ge.variant_of else None
        pv = (pe.variant_of.of_episode_id, pe.variant_of.omitted_intervention_id) if pe.variant_of else None
        fields["variant_of"] += gv == pv
        gd = sorted(s for s in ge.source_ids if not s.startswith(("record:", "table:")))
        pd = sorted(s for s in pe.source_ids if not s.startswith(("record:", "table:")))
        fields["documents"] += gd == pd
        gp, pp = _pointer_paths(ge), _pointer_paths(pe)
        for key, path in gp.items():
            if key in pp:
                ptr_total += 1
                ptr_same += pp[key] == path
    facts = {k: _prf(v) for k, v in tot.items()}
    if not verdicts:
        return {"facts": facts}
    n = len(pairs)
    errors = [f for f in [*pred.findings, *validate_dataset(pred)] if f.severity is Severity.ERROR]
    rg, rp = build_report(gold), build_report(pred)
    per_family = {}
    for fg in rg.families:
        fp = next(x for x in rp.families if x.family == fg.family)
        pred_eligible = set(fp.eligible_episode_ids)
        per_family[fg.family.value] = {
            "gold": fg.status.value,
            "pred": fp.status.value,
            "gold_eligible": len(fg.eligible_episode_ids),
            "pred_eligible": len(fp.eligible_episode_ids),
            "same_status": fg.status == fp.status,
            "same_eligible": set(fg.eligible_episode_ids) == {k for k, v in pairs.items() if v in pred_eligible}
            and len(pred_eligible) == len(fg.eligible_episode_ids),
        }
    return {
        "episodes": {"gold": len(g), "pred": len(p), "aligned": n},
        "episode_fields": {k: f"{fields[k]}/{n}" for k in ("time_model", "time_unit", "split", "cutoff", "variant_of", "documents")},
        "facts": facts,
        "observation_pointers_same": f"{ptr_same}/{ptr_total}",
        "errors": len(errors),
        "error_codes": dict(Counter(f.code for f in errors)),
        "verdicts": per_family,
        "verdicts_match": sum(v["same_status"] and v["same_eligible"] for v in per_family.values()),
        "families": len(per_family),
    }
