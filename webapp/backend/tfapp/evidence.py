"""Which parts of the dataset support a question family: read-only, built on the frozen core.

The report says how many episodes pass each requirement. This shows which ones, and why, by running
the core's own requirement tests again on the same dataset the report was built from: the core's
``ingest`` with the run's mapping edits and plan, then the run's stored evidence links, as
``Pipeline.build_report`` reads it. Before anything is shown, the report is rebuilt from that
dataset and its digest must equal the stored report's, so these results are the report's results.
The loop mirrors ``capability.report._verdict``: required checks in order, stopping at the first
that fails; quality checks only on episodes that pass every required one.

The one thing the app decides is which facts count as a family's evidence (``evidence`` below):
one rule per family, never per dataset, following what that family's requirements read:

* direct: the facts a question can read out, i.e. the core's answer facts (observed readings,
  realised events, relations and outcomes; not model guesses or scheduled inputs);
* predictive: the facts after the cutoff, which are held back as private truth (the core's future
  facts), and, for order-only data, the 'before' relations that give the order;
* counterfactual: for each alternative run that qualifies (or, if none does, each declared one), the
  intervention it leaves out, and the readings after that intervention in the base run and in the
  alternative run (the matched comparison the answer rests on);
* explanation: the same matched comparison when one qualifies; otherwise the relations whose
  pattern (event type, event type, relation) also occurs in another episode, with their two events;
* clarification: the readings and events that make a selector ambiguous: several entities measured
  with different values at one time point, a quantity whose value changes over time, or event types
  followed by different successors in other episodes.

Nothing here records anything or changes the report, the gate or the run.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from collections import Counter, defaultdict
from typing import Any

from traceforge.capability.contracts import CONTRACTS, Context, Family, Kind, _answer_facts, _before_edges, _future_facts
from traceforge.capability.report import build_report
from traceforge.ingest import ingest
from traceforge.ingest.manifest import Manifest
from traceforge.link import apply_links
from traceforge.review.packet import where_in_files
from traceforge.run.gates import report_digest
from traceforge.run.models import interpretation_digest
from traceforge.trace.model import Episode, Event, Observation, Outcome, Provenance, Relation
from traceforge.trace.timeline import step_positions

from .jobs import UserFacing

EPISODES = 50      # episodes listed per group
FILES = 30         # file and field rows at the dataset level
FACTS = 60         # facts listed for one episode
WHY = 300          # characters of a one-line summary

_lock = threading.Lock()
_cache: dict[str, dict[str, Any]] = {}

ROLE_WORDS = {
    "direct": "a fact a question can read out",
    "predictive": "held back after the cutoff, or the order before it",
    "counterfactual": "the left-out intervention and the readings after it, in both runs",
    "explanation": "the comparison an answer rests on",
    "clarification": "what makes a selector ambiguous",
}


# ----------------------------------------------------------------------------- the report's own dataset


def _state(project) -> dict[str, Any]:
    run = project.run
    if run is None or run.report_digest is None:
        raise UserFacing("There is no evidence report yet.")
    key = f"{project.id}:{run.id}:{run.report_digest}"
    with _lock:
        hit = _cache.get(key)
    if hit is not None:
        return hit
    report, digest = project.pipeline.report(run.id)  # read-only, checked against its recorded digest
    result = ingest(run.bundle_path, run.mapping_edits, strict_edits=True, plan=run.reading_plan)
    links = project.pipeline._link_set(run)  # reads the stored link set; checks its digest
    if links is not None:
        apply_links(result.dataset, links, interpretation_digest(run.mapping_edits.digest(), result.plan.digest() if result.plan else None))
    ds = result.dataset
    if report_digest(build_report(ds)) != digest:
        raise UserFacing("The data no longer gives the report on record, so its evidence cannot be shown. Build the report again.")
    ctx = Context(ds)
    hosts = [e for e in ds.episodes if e.id not in ctx.reserved]
    families = {}
    for v in report.families:
        rows = {e.id: _checks(v.family, e, ctx) for e in hosts}
        families[v.family.value] = {"verdict": v, "rows": rows}
    manifest = Manifest.model_validate_json((Path(run.bundle_path) / "manifest.json").read_text(encoding="utf-8"))
    tables = {t.id: t.path for t in manifest.tables}  # table id -> its file, to name the variants table's file
    state = {"ds": ds, "ctx": ctx, "hosts": hosts, "families": families, "plan": run.reading_plan, "digest": digest, "files": {}, "tables": tables}
    with _lock:
        if len(_cache) > 6:
            _cache.clear()
        _cache[key] = state
    return state


def _checks(family: Family, ep: Episode, ctx: Context) -> dict[str, Any]:
    """One episode's requirement results, in the report's order and with its stopping rule."""
    reqs = CONTRACTS[family]
    required = [r for r in reqs if r.kind is Kind.REQUIRED]
    quality = [r for r in reqs if r.kind is Kind.QUALITY]
    out, ok = [], True
    for r in required:
        c = r.test(ep, ctx)
        out.append({"id": r.id, "kind": r.kind.value, "text": r.description, "status": "passed" if c.passed else "failed", "detail": c.detail, "caveat": c.caveat})
        if not c.passed:
            ok = False
            break
    checked = {o["id"] for o in out}
    out += [{"id": r.id, "kind": r.kind.value, "text": r.description, "status": "not checked", "detail": "", "caveat": None}
            for r in required if r.id not in checked]
    for r in quality:
        if ok:
            c = r.test(ep, ctx)
            out.append({"id": r.id, "kind": r.kind.value, "text": r.description, "status": "passed" if c.passed else "failed", "detail": c.detail, "caveat": c.caveat})
        else:
            out.append({"id": r.id, "kind": r.kind.value, "text": r.description, "status": "not checked", "detail": "", "caveat": None})
    return {"eligible": ok, "checks": out}


# ----------------------------------------------------------------------------- which facts are evidence


def evidence(family: str, ep: Episode, ctx: Context) -> list[tuple[str, Any, Episode]]:
    """(what it is, fact, the episode it belongs to) for one episode and family. See the module docstring."""
    out: list[tuple[str, Any, Episode]] = []
    if family == "direct":
        out = [("readable fact", f, ep) for f in _answer_facts(ep)]
    elif family == "predictive":
        if ep.time_model.value == "ordinal":
            out += [("order: a 'before' relation", r, ep) for r in _before_edges(ep)]
        out += [("after the cutoff", f, ep) for f in _future_facts(ep)]
    elif family in ("counterfactual", "explanation"):
        pairs = ctx.pairs(ep)
        good = [p for p in pairs if p.qualifies]
        if family == "counterfactual" or good:
            for p in good or pairs:
                alt = ctx.episodes.get(p.variant_id)
                omitted = next((e for e in ep.events if alt and alt.variant_of and e.id == alt.variant_of.omitted_intervention_id), None)
                if omitted is not None:
                    out.append(("the left-out intervention", omitted, ep))
                if p.onset is not None:
                    out += [("readings after the left-out action, in this run", o, ep) for o in _after(ep, p.onset)]
                    if alt is not None:
                        out += [("readings after the left-out action, in the re-run", o, alt) for o in _after(alt, p.onset)]
        else:
            types = {e.id: e for e in ep.events}
            for r in ep.relations:
                if r.provenance is Provenance.PREDICTED or r.source_id not in types or r.target_id not in types:
                    continue
                key = (types[r.source_id].type, types[r.target_id].type, r.relation.value)
                if len(ctx.pattern_episodes.get(key, ())) > 1:
                    out += [("a relation another episode shares", r, ep), ("an event of a shared relation", types[r.source_id], ep), ("an event of a shared relation", types[r.target_id], ep)]
    elif family == "clarification":
        out = _ambiguous(ep, ctx)
    seen, unique = set(), []
    for role, f, owner in out:  # one fact once, under its first role
        k = (owner.id, type(f).__name__, getattr(f, "id", None) or id(f))
        if k not in seen:
            seen.add(k)
            unique.append((role, f, owner))
    return unique


def _after(ep: Episode, onset: float) -> list[Observation]:
    keys = step_positions(ep)
    return [o for o in ep.observations if o.step_id and keys.get(o.step_id) is not None and keys[o.step_id] > onset and o.provenance is not Provenance.PREDICTED]


def _ambiguous(ep: Episode, ctx: Context) -> list[tuple[str, Any, Episode]]:
    def v(o):
        return json.dumps(o.value) if isinstance(o.value, list) else o.value
    by_step, by_series = defaultdict(list), defaultdict(list)
    for o in ep.observations:
        if o.step_id is None or o.provenance is Provenance.PREDICTED:
            continue
        by_step[(o.step_id, o.quantity, o.unit)].append(o)
        by_series[(o.entity_id, o.quantity)].append(o)
    out = []
    for group in by_step.values():
        if len({o.entity_id for o in group}) > 1 and len({v(o) for o in group}) > 1:
            out += [("readings that differ between entities at one time", o, ep) for o in group]
    for group in by_series.values():
        if len({v(o) for o in group}) > 1:
            out += [("readings that change over time", o, ep) for o in group]
    for e in ep.events:
        mine = ctx.successor_types.get(e.type, {}).get(ep.id)
        if mine and any(other != mine for eid, other in ctx.successor_types[e.type].items() if eid != ep.id):
            out.append(("an event type followed by different events elsewhere", e, ep))
    return out


# ----------------------------------------------------------------------------- where facts are


def _pointer(f):
    return getattr(f, "origin", None) or (f.evidence[0] if getattr(f, "evidence", None) else None)


def _file_field(f, ds) -> tuple[str, str]:
    """The file a fact was read from and its field, with list positions as '*'."""
    p = _pointer(f)
    src = ds.sources.get(p.source_id) if p else None
    if p is None or src is None or not src.origins:
        return ("(no file location)", "")
    if p.kind == "text_span":
        return (src.origins[0].path, "text")
    if p.kind == "table_cell":
        o = src.origins[0]
        return (o.path + (f", sheet {o.sheet}" if o.sheet else ""), p.column or "")
    key = (p.path or "").split("/")[1] if (p.path or "").count("/") else ""
    origin = next((o for o in src.origins if key in o.keys), None) or next((o for o in src.origins if not o.keys), src.origins[0])
    return (origin.path, re.sub(r"/\d+(?=/|$)", "/*", p.path or ""))


def _label(f) -> str:
    def short(x):
        x = float(f"{x:.6g}") if isinstance(x, float) else x
        s = x if isinstance(x, str) else json.dumps(x, default=str)
        return s if len(s) <= 50 else s[:47] + "..."
    if isinstance(f, Observation):
        return f"{f.quantity} of {f.entity_id} = {short(f.value)}" + (f" {f.unit}" if f.unit else "")
    if isinstance(f, Event):
        return f"event {f.type}" + (f", {short(f.label)}" if f.label and f.label != f.type else "")
    if isinstance(f, Relation):
        return f"{f.source_id} {f.label} {f.target_id}"
    if isinstance(f, Outcome):
        return f"outcome {f.name} = {short(f.value)}"
    return type(f).__name__


_RUN = re.compile(r"^(.*), in (this run|the re-run)$")


def what_it_holds(roles: Counter) -> str:
    """One label for a file and field whose facts play several roles: roles that differ only by
    which run they come from become "..., in both runs"; other roles are listed once, with "and"."""
    names = [r for r, _ in roles.most_common()]
    out: list[str] = []
    for r in names:
        m = _RUN.match(r)
        base = m.group(1) if m else r
        both = m is not None and {f"{base}, in this run", f"{base}, in the re-run"} <= set(names)
        label = f"{base}, in both runs" if both else r
        if label not in out:
            out.append(label)
    return " and ".join(out)


# ----------------------------------------------------------------------------- the three views


def _why(row) -> str:
    text = "; ".join(c["detail"] for c in row["checks"] if c["status"] == "passed" and c["detail"])
    return text[:WHY] + ("..." if len(text) > WHY else "")


def _failed(row) -> dict[str, Any]:
    c = next(c for c in row["checks"] if c["status"] == "failed")
    return {"requirement": c["id"], "text": c["text"], "reason": c["detail"]}


def _family(state, family: str) -> dict[str, Any]:
    if family not in state["families"]:
        raise KeyError(family)
    return state["families"][family]


def _lists(state, family: str, find: str = "") -> dict[str, Any]:
    fam = _family(state, family)
    rows = fam["rows"]
    eligible = set(fam["verdict"].eligible_episode_ids)
    hosts = [e for e in state["hosts"] if find.lower() in e.id.lower()]
    yes = [e for e in hosts if e.id in eligible]
    no = [e for e in hosts if e.id not in eligible]
    return {
        "supporting": {"total": len(yes), "episodes": [{"id": e.id, "why": _why(rows[e.id])} for e in yes[:EPISODES]]},
        "others": {"total": len(no), "episodes": [{"id": e.id, **_failed(rows[e.id])} for e in no[:EPISODES]]},
    }


def overview(project, family: str) -> dict[str, Any]:
    state = _state(project)
    fam = _family(state, family)
    v = fam["verdict"]
    if family not in state["files"]:
        counts: Counter = Counter()
        roles: dict[tuple[str, str], Counter] = defaultdict(Counter)
        ctx, ds = state["ctx"], state["ds"]
        for e in state["hosts"]:
            if e.id in set(v.eligible_episode_ids):
                for role, f, _ in evidence(family, e, ctx):
                    k = _file_field(f, ds)
                    counts[k] += 1
                    roles[k][role] += 1
        files = [{"file": k[0], "field": k[1], "count": n, "what": what_it_holds(roles[k])} for k, n in counts.most_common(FILES)]
        plan = state["plan"]
        declared = sum(len(ctx.variants_of.get(i, [])) for i in v.eligible_episode_ids)
        if family in ("counterfactual", "explanation") and plan is not None and plan.variants is not None and declared:
            files.insert(0, {"file": state["tables"].get(plan.variants.table, plan.variants.table), "field": f"{plan.variants.alternative}, {plan.variants.of}, {plan.variants.omitted}",
                             "count": declared, "what": "rows declaring a re-run of these episodes"})
        state["files"][family] = {"files": files, "more": max(0, len(counts) - FILES), "facts": sum(counts.values())}
    return {
        "family": family, "status": v.status.value, "eligible": v.eligible_episodes, "total": v.total_episodes, "summary": v.summary,
        "evidence_rule": ROLE_WORDS[family],
        "requirements": [{"id": r.id, "kind": r.kind.value, "text": r.description, "passed": r.passed, "of": r.evaluated} for r in v.requirements],
        **state["files"][family],
        **_lists(state, family),
    }


def find(project, family: str, text: str) -> dict[str, Any]:
    return _lists(_state(project), family, text[:200])


def episode(project, family: str, episode_id: str) -> dict[str, Any]:
    state = _state(project)
    fam = _family(state, family)
    row = fam["rows"].get(episode_id)
    if row is None:
        raise KeyError(episode_id)
    ep = state["ctx"].episodes[episode_id]
    facts = evidence(family, ep, state["ctx"]) if row["eligible"] else []
    by_file: dict[str, list] = defaultdict(list)
    for role, f, owner in facts:
        by_file[_file_field(f, state["ds"])[0]].append((role, f, owner))
    shown, share = [], max(5, FACTS // max(1, len(by_file)))  # each file gets its share, so none is listed empty
    for file, items in sorted(by_file.items(), key=lambda kv: -len(kv[1])):
        take = items[:share]
        shown.append({"file": file, "count": len(items), "more": len(items) - len(take), "facts": [
            {"what": role, "label": _label(f), "where": (where_in_files(_pointer(f), state["ds"].sources.get(_pointer(f).source_id)) if _pointer(f) else None),
             "episode": owner.id} for role, f, owner in take]})
    return {"id": episode_id, "family": family, "eligible": row["eligible"], "checks": row["checks"], "evidence_rule": ROLE_WORDS[family],
            "facts": len(facts), "files": shown}
