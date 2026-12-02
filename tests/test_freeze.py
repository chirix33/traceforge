import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from test_chronocti_adapter import make_bundle as make_cti_bundle
from test_run import BY, CONSISTENT_ROWS, approve1, clock, sim_bundle
from test_simphysqa_adapter import DRIVING
from traceforge.capability import Family, Status, build_report
from traceforge.freeze import (
    Cutoff,
    CutoffRule,
    FreezeOptions,
    FreezePlan,
    NoCutoff,
    PrivateSeal,
    SealBroken,
    choose_cutoff,
    fact_index,
    freeze,
    partition,
    public_view,
    public_views,
    verify_seal,
)
from traceforge.freeze.boundary import text_policies
from traceforge.ingest import ingest
from traceforge.run import (
    Action,
    ApprovalStale,
    DataChanged,
    FamilyApproval,
    Gate2Request,
    InvalidTransition,
    Pipeline,
    RunState,
    RunStore,
    weaknesses,
)
from traceforge.run.__main__ import main as cli
from traceforge.run.gates import decide_gate2, report_digest
from traceforge.trace import (
    Entity,
    Episode,
    Event,
    EventRole,
    Observation,
    Pointer,
    Relation,
    Source,
    Step,
    TemporalRelation,
    TimeModel,
    TraceDataset,
)

BUNDLES = Path(__file__).resolve().parents[1] / "bundles"
GROUP = DRIVING["metadata"]["base_scenario_id"]


def approve_all(report, dataset, families=None):
    """A Gate 2 decision approving every available family, all caveats acknowledged."""
    digest = report_digest(report)
    choices = [
        FamilyApproval(family=v.family, acknowledged_weaknesses=[w.id for w in weaknesses(v)], acknowledged_caveats=bool(v.caveats))
        for v in report.families
        if v.status is not Status.UNSUPPORTED and (families is None or v.family in families)
    ]
    request = Gate2Request(action=Action.APPROVE, decided_by=BY, report_digest=digest, families=choices)
    decision = decide_gate2(report, digest, dataset.source_digest or "", "m", request, datetime(2026, 11, 2, tzinfo=UTC))
    return decision, hashlib.sha256(decision.model_dump_json().encode()).hexdigest()


def frozen(dataset, families=None, options=None):
    decision, digest = approve_all(build_report(dataset), dataset, families)
    return freeze(dataset, decision, digest, options)


# ------------------------------------------------------------------ boundary: timed episodes


def timed(declared="s1"):
    steps = [Step(id=f"s{i}", index=i, t=float(i)) for i in range(4)]
    obs = [Observation(id=f"x{i}", entity_id="a", quantity="x", value=i, step_id=f"s{i}") for i in range(4)]
    obs.append(Observation(id="mass", entity_id="a", quantity="mass", value=2.0))
    events = [
        Event(id="push", type="push", role=EventRole.INTERVENTION, scheduled=True, t_start=2.5, t_end=2.6),
        Event(id="early", type="contact", t_start=0.5, t_end=0.7),
        Event(id="spans", type="contact", t_start=0.9, t_end=1.5),
        Event(id="late", type="contact", t_start=3.0),
    ]
    rels = [
        Relation(source_id="early", target_id="spans", relation=TemporalRelation.BEFORE, label="b"),
        Relation(source_id="early", target_id="push", relation=TemporalRelation.BEFORE, label="b"),
    ]
    return Episode(
        id="e",
        time_model=TimeModel.CONTINUOUS,
        time_unit="s",
        entities=[Entity(id="a", kind="thing")],
        steps=steps,
        observations=obs,
        events=events,
        relations=rels,
        declared_cutoff_step_id=declared,
    )


def test_timed_partition_rules():
    ep = timed()
    cut = choose_cutoff(ep)
    assert (cut.rule, cut.step_id, cut.position) == (CutoffRule.DECLARED, "s1", 1.0)
    public, private = partition(ep, cut)
    assert {"step:s0", "step:s1", "observation:x0", "observation:x1", "observation:mass"} <= public
    assert {"step:s2", "step:s3", "observation:x2", "observation:x3"} <= private
    # declared in advance -> public; over by the cutoff -> public; still running or later -> private
    assert {"event:push", "event:early"} <= public and {"event:spans", "event:late"} <= private
    assert "relation:early->push:before:b" in public and "relation:early->spans:before:b" in private
    assert public | private == set(fact_index(ep)) and not public & private


def test_cutoff_must_precede_the_omitted_intervention():
    ep = timed(declared="s3")  # declared cutoff after the push
    cut = choose_cutoff(ep, before=2.5)
    assert cut.rule is CutoffRule.MIDDLE_STEP and cut.position < 2.5
    with pytest.raises(NoCutoff):
        choose_cutoff(ep, before=0.0)
    ep.declared_cutoff_step_id = None
    assert choose_cutoff(ep).rule is CutoffRule.MIDDLE_STEP


def test_no_cutoff_leaves_everything_public():
    ep = timed()
    public, private = partition(ep, Cutoff(rule=CutoffRule.NONE))
    assert private == set() and public == set(fact_index(ep))


# ------------------------------------------------------------------ boundary: order-only episodes


def ordinal(edges, isolated=(), spans=False, text="Alpha. Beta. Gamma. Delta."):
    names = sorted({x for e in edges for x in e[:2]} | set(isolated))
    offsets = {n: (i * 3, i * 3 + 2) for i, n in enumerate(names)}
    def span(n):
        return [Pointer(source_id="doc", kind="text_span", start=offsets[n][0], end=offsets[n][1])] if spans else []

    events = [Event(id=n, type=n, evidence=span(n)) for n in names]
    # a relation is told where its later event is told
    rels = [Relation(source_id=a, target_id=b, relation=TemporalRelation(r), label=r, evidence=span(b)) for a, b, r in edges]
    ep = Episode(id="r", time_model=TimeModel.ORDINAL, source_ids=["doc"], events=events, relations=rels)
    return ep, {"doc": Source(id="doc", media_type="text/plain", text=text)}


def test_order_cut_keeps_overlapping_events_together_and_isolated_ones_private():
    ep, _ = ordinal([("A", "B", "before"), ("B", "C", "overlap"), ("C", "D", "before")], isolated=["Z"])
    cut = choose_cutoff(ep)
    public, private = partition(ep, cut)
    events_public = {k for k in public if k.startswith("event:")}
    assert events_public in ({"event:A"}, {"event:A", "event:B", "event:C"})
    assert ("event:B" in public) == ("event:C" in public)  # overlap group never split
    assert "event:Z" in private  # no temporal relation: not known to be before the cut
    assert "event:D" in private


def test_contradictory_order_has_no_cut():
    ep, _ = ordinal([("A", "B", "before"), ("A", "B", "overlap")])
    with pytest.raises(NoCutoff, match="both before and alongside"):
        choose_cutoff(ep)


def test_text_is_withheld_truncated_or_shown():
    ep, sources = ordinal([("A", "B", "before"), ("B", "C", "before")])
    public, private = partition(ep, choose_cutoff(ep))
    (policy,) = text_policies(ep, sources, private)
    assert policy.shown == "withheld"
    view = public_view(ep, public, [policy], sources)
    assert view.texts == {} and view.episode.source_ids == []

    ep, sources = ordinal([("A", "B", "before"), ("B", "C", "before")], spans=True)
    public, private = partition(ep, choose_cutoff(ep))
    (policy,) = text_policies(ep, sources, private)
    assert policy.shown == "truncated"
    view = public_view(ep, public, [policy], sources)
    first_private = min(e.evidence[0].start for e in ep.events if f"event:{e.id}" in private)
    assert view.texts["doc"] == sources["doc"].text[:first_private]

    (policy,) = text_policies(ep, sources, set())
    assert policy.shown == "full"


# ------------------------------------------------------------------ freezer


def test_freeze_simphysqa_pair(tmp_path):
    ds = ingest(sim_bundle(tmp_path / "b")).dataset
    plan, seal = frozen(ds)
    (fe,) = plan.episodes
    assert fe.episode_id == GROUP and fe.cutoff.rule is CutoffRule.DECLARED and fe.split == "development"
    families = {f.family: f for f in plan.families}
    (pair,) = families[Family.COUNTERFACTUAL].pairs
    assert pair.onset > fe.cutoff.position and pair.latest_target == 2.0
    assert families[Family.EXPLANATION].mode == "controlled"
    alt = DRIVING["sample_id"] + "-omit"
    assert plan.reserved == {alt: GROUP}
    sealed = {s.episode_id: s for s in seal.episodes}
    alt_ep = next(e for e in ds.episodes if e.id == alt)
    assert set(sealed[alt].private_keys) == set(fact_index(alt_ep))  # the alternative is private in full
    verify_seal(ds, plan, seal)


def test_public_views_hold_no_private_fact(tmp_path):
    ds = ingest(sim_bundle(tmp_path / "b")).dataset
    plan, seal = frozen(ds)
    views = public_views(ds, plan)
    sealed = {s.episode_id: set(s.private_keys) for s in seal.episodes}
    for eid, view in views.items():  # fact keys are per episode: compare each view with its own seal
        assert not set(fact_index(view.episode)) & sealed[eid]
        assert view.episode.source_ids == [] and view.episode.variant_of is None
    assert set(views) == {GROUP}  # the alternative run has no public view
    t_cut = plan.episodes[0].cutoff.position
    assert max(s.t for s in views[GROUP].episode.steps) == t_cut


def test_freeze_is_deterministic_and_splits_are_seeded(tmp_path):
    ds = ingest(make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS)).dataset
    assert frozen(ds) == frozen(ds)
    for ep in ds.episodes:
        ep.split = None
    plans = [frozen(ds, options=FreezeOptions(seed=s))[0] for s in range(12)]
    assert all(e.split_origin == "assigned" for p in plans for e in p.episodes)
    assert len({tuple(e.split for e in p.episodes) for p in plans}) > 1
    with pytest.raises(ValueError, match="sum to 1"):
        FreezeOptions(split_ratios={"train": 0.5, "test": 0.4})


def test_seal_and_boundary_detect_changes(tmp_path):
    ds = ingest(sim_bundle(tmp_path / "b")).dataset
    plan, seal = frozen(ds)
    ep = next(e for e in ds.episodes if e.id == GROUP)
    future = next(o for o in ep.observations if o.step_id and f"observation:{o.id}" in seal.episodes[0].private_keys)
    future.value = 123.0
    with pytest.raises(SealBroken, match="private facts changed"):
        verify_seal(ds, plan, seal)

    ds = ingest(sim_bundle(tmp_path / "c")).dataset
    ep = next(e for e in ds.episodes if e.id == GROUP)
    ep.observations[0].value = -1.0  # a public, observed reading
    with pytest.raises(SealBroken, match="public facts differ"):
        public_views(ds, plan)
    forged = seal.model_copy(update={"seal": "0" * 64})
    with pytest.raises(SealBroken, match="does not match the plan"):
        verify_seal(ingest(sim_bundle(tmp_path / "d")).dataset, plan, forged)


def test_approved_episode_without_a_cut_is_dropped_with_reason():
    ep, sources = ordinal([("A", "B", "before"), ("A", "B", "overlap")])
    ds = TraceDataset(dataset_id="t", domain="test", adapter="none", sources=sources, episodes=[ep])
    report = build_report(ds)
    assert {v.family: v.status for v in report.families}[Family.PREDICTIVE] is Status.UNSUPPORTED
    decision, digest = approve_all(report, ds)
    # force predictive into the approval to exercise the freeze's own guard
    decision.approved.append(decision.approved[0].model_copy(update={"family": Family.PREDICTIVE}))
    plan, _ = freeze(ds, decision, digest)
    pred = next(f for f in plan.families if f.family is Family.PREDICTIVE)
    assert pred.episode_ids == [] and "no usable cutoff" in pred.dropped["r"]


# ------------------------------------------------------------------ pipeline + CLI


@pytest.fixture
def pipeline(tmp_path):
    return Pipeline(RunStore(tmp_path / "runs"), clock=clock())


def to_families_approved(p, bundle):
    run = approve1(p, p.start(bundle))
    run, report, digest = p.build_report(run.id)
    decision, _ = approve_all(report, ingest(bundle).dataset)
    request = Gate2Request(
        action=Action.APPROVE,
        decided_by=BY,
        report_digest=digest,
        families=[
            FamilyApproval(family=a.family, acknowledged_weaknesses=[w.id for w in a.weaknesses], acknowledged_caveats=bool(a.caveats))
            for a in decision.approved
        ],
    )
    return p.gate2(run.id, request)


def test_pipeline_freeze_and_frozen_views(pipeline, tmp_path):
    bundle = sim_bundle(tmp_path / "b")
    run = pipeline.start(bundle)
    with pytest.raises(InvalidTransition, match="cannot freeze"):
        pipeline.freeze(run.id)
    run = to_families_approved(pipeline, sim_bundle(tmp_path / "b2"))
    run = pipeline.freeze(run.id, actor=BY)
    assert run.state is RunState.FROZEN and run.history[-1].kind == "frozen"
    plan, views = pipeline.frozen(run.id)
    assert plan.seal == run.history[-1].detail["seal"] and set(views) == {GROUP}

    sealed_path = pipeline.store.root / run.id / "attempt-1" / "sealed.json"
    seal = PrivateSeal.model_validate_json(sealed_path.read_text(encoding="utf-8"))
    seal.episodes[0].digest = "0" * 64
    sealed_path.write_text(seal.model_dump_json(), encoding="utf-8")
    with pytest.raises(SealBroken):
        pipeline.frozen(run.id)


def test_freeze_refuses_changed_data_and_stale_approval(pipeline, tmp_path, monkeypatch):
    bundle = sim_bundle(tmp_path / "b")
    run = to_families_approved(pipeline, bundle)
    import traceforge.run.pipeline as pipeline_module

    real = pipeline_module.build_report
    monkeypatch.setattr(pipeline_module, "build_report", lambda ds: real(ds).model_copy(update={"checker_version": "9.9"}))
    with pytest.raises(ApprovalStale):
        pipeline.freeze(run.id)
    monkeypatch.undo()
    assert pipeline.store.load(run.id).state is RunState.FAMILIES_APPROVED

    (bundle / "pairs.json").write_text((bundle / "pairs.json").read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(DataChanged):
        pipeline.freeze(run.id)
    assert pipeline.store.load(run.id).state is RunState.NEEDS_REVISION


def test_cli_freeze(tmp_path, capsys):
    store = RunStore(tmp_path / "runs")
    run = to_families_approved(Pipeline(store), sim_bundle(tmp_path / "b"))
    assert cli(["--runs", str(tmp_path / "runs"), "freeze", run.id, "--by", BY, "--seed", "7"]) == 0
    out = capsys.readouterr().out
    assert "frozen" in out and "counterfactual" in out and "1 pairs" in out and "seed 7" in out
    plan = store.read_artifact(store.load(run.id), "freeze", FreezePlan)
    assert plan.options.seed == 7


# ------------------------------------------------------------------ real bundles


def real(name):
    path = BUNDLES / name
    if not path.is_dir():
        pytest.skip(f"bundle {name} not built")
    ds = ingest(path).dataset
    plan, seal = frozen(ds)
    verify_seal(ds, plan, seal)
    return ds, plan, {f.family: f for f in plan.families}


def test_real_chronocti_freeze():
    ds, plan, families = real("chronocti-eval")
    pred = families[Family.PREDICTIVE]
    assert len(pred.episode_ids) == 42 and pred.dropped == {}  # Gate 2 and the freeze agree
    cut = [e for e in plan.episodes if e.cutoff.rule is CutoffRule.ORDER]
    assert len(cut) == 42 and all(t.shown == "withheld" for e in cut for t in e.texts)
    uncut = [e for e in plan.episodes if e.cutoff.rule is CutoffRule.NONE]
    assert all(t.shown == "full" for e in uncut for t in e.texts)


def test_real_spq02_freeze():
    ds, plan, families = real("simphysqa-spq02-pairs")
    cf = families[Family.COUNTERFACTUAL]
    assert len(cf.pairs) == 8 and all(p.onset > 0.2 for p in cf.pairs)
    assert sorted(p.latest_target for p in cf.pairs) == [1.0] * 6 + [2.0] * 2
    assert len(plan.reserved) == 8 and families[Family.EXPLANATION].mode == "controlled"
