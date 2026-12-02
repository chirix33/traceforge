from pathlib import Path

import pytest

from traceforge.capability import Family, NotReadyForGate2, Status, build_report, contract_spec
from traceforge.ingest import ingest
from traceforge.trace import (
    Entity,
    Episode,
    Event,
    EventRole,
    Observation,
    Pointer,
    Provenance,
    Relation,
    Source,
    Step,
    TemporalRelation,
    TimeModel,
    TraceDataset,
    VariantLink,
)

BUNDLES = Path(__file__).resolve().parents[1] / "bundles"


def verdicts(ds):
    report = build_report(ds)
    return {v.family: v for v in report.families}


def status(ds):
    return {f.value: v.status.value for f, v in verdicts(ds).items()}


# ---------------------------------------------------------------- tiny continuous world

RECORD = {"values": {}}


def run(id, values, intervention_at=0.5, cutoff="s1", omitted=None):
    """A run with steps at t=0..4 (cutoff at t=1) and two entities measured each step."""
    steps = [Step(id=f"s{i}", index=i, t=float(i)) for i in range(5)]
    obs = []
    for i, v in enumerate(values):
        for ent, val in (("a", v), ("b", v + 10)):
            path = f"/values/{id}-{ent}-{i}"
            RECORD["values"][f"{id}-{ent}-{i}"] = val
            obs.append(
                Observation(
                    id=f"{ent}{i}",
                    entity_id=ent,
                    quantity="x",
                    value=val,
                    step_id=f"s{i}",
                    evidence=[Pointer(source_id="rec", kind="json_pointer", path=path)],
                )
            )
    events = []
    if intervention_at is not None:
        events.append(Event(id="push", type="push", role=EventRole.INTERVENTION, scheduled=True, t_start=intervention_at))
    return Episode(
        id=id,
        time_model=TimeModel.CONTINUOUS,
        time_unit="s",
        entities=[Entity(id="a", kind="thing"), Entity(id="b", kind="thing")],
        steps=steps,
        observations=obs,
        events=events,
        declared_cutoff_step_id=cutoff,
        variant_of=VariantLink(of_episode_id="base", omitted_intervention_id=omitted) if omitted else None,
    )


def world(*episodes):
    return TraceDataset(
        dataset_id="w",
        domain="test",
        adapter="none",
        sources={"rec": Source(id="rec", media_type="application/json", data=RECORD)},
        episodes=list(episodes),
    )


def test_single_run_supports_direct_predictive_clarification_only():
    assert status(world(run("base", [0, 1, 2, 3, 4], intervention_at=1.5))) == {
        "direct": "supported",
        "predictive": "supported",
        "counterfactual": "not_supported",
        "explanation": "not_supported",
        "clarification": "supported",
    }


def test_matched_alternative_unlocks_counterfactual_and_explanation():
    base = run("base", [0, 1, 2, 3, 4], intervention_at=1.5)
    alt = run("alt", [0, 1, 7, 8, 9], intervention_at=None, omitted="push")
    v = verdicts(world(base, alt))
    assert v[Family.COUNTERFACTUAL].status is Status.SUPPORTED
    assert v[Family.EXPLANATION].status is Status.SUPPORTED
    # the alternative is private evidence, not a hosted episode
    assert v[Family.DIRECT].total_episodes == 1
    assert build_report(world(base, alt)).reserved_alternatives == 1


def test_intervention_inside_observed_window_is_rejected():
    base = run("base", [0, 1, 2, 3, 4], intervention_at=0.5)  # cutoff is t=1
    alt = run("alt", [0, 1, 7, 8, 9], intervention_at=None, omitted="push")
    v = verdicts(world(base, alt))[Family.COUNTERFACTUAL]
    assert v.status is Status.UNSUPPORTED
    req = {r.id: r for r in v.requirements}
    assert req["intervention-after-cutoff"].passed == 0


def test_alternative_with_different_prefix_is_rejected():
    base = run("base", [0, 1, 2, 3, 4], intervention_at=1.5)
    alt = run("alt", [0, 5, 7, 8, 9], intervention_at=None, omitted="push")  # differs at t=1
    v = verdicts(world(base, alt))[Family.COUNTERFACTUAL]
    assert v.status is Status.UNSUPPORTED
    assert "prefix differs" in {r.id: r for r in v.requirements}["prefix-matches"].example_failure


def test_shorter_alternative_adds_a_horizon_caveat():
    base = run("base", [0, 1, 2, 3, 4], intervention_at=1.5)
    alt = run("alt", [0, 1, 7, 8, 9], intervention_at=None, omitted="push")
    alt.steps = alt.steps[:3]
    alt.observations = [o for o in alt.observations if o.step_id in {"s0", "s1", "s2"}]
    v = verdicts(world(base, alt))[Family.COUNTERFACTUAL]
    assert v.status is Status.SUPPORTED
    assert v.caveats and "at or before 2 s" in v.caveats[0]


def test_constant_values_leave_no_clarification_selector():
    base = run("base", [3, 3, 3, 3, 3], intervention_at=None)
    base.observations = [o for o in base.observations if o.entity_id == "a"]
    v = verdicts(world(base))
    assert v[Family.CLARIFICATION].status is Status.UNSUPPORTED


def test_unbound_or_derived_facts_degrade_but_do_not_block():
    base = run("base", [0, 1, 2, 3, 4], intervention_at=None)
    base.observations[0].evidence = []
    base.observations[1].provenance = Provenance.DERIVED
    v = verdicts(world(base))[Family.DIRECT]
    assert v.status is Status.DEGRADED
    weak = {r.id for r in v.requirements if r.passed < r.evaluated}
    assert weak == {"answers-bound-to-source", "facts-not-derived"}
    assert len(v.unlock) == 2


def test_predicted_facts_are_never_answers():
    base = run("base", [0, 1, 2, 3, 4], intervention_at=None)
    for o in base.observations:
        o.provenance = Provenance.PREDICTED
    assert verdicts(world(base))[Family.DIRECT].status is Status.UNSUPPORTED


# ---------------------------------------------------------------- ordinal / text world


def report_episode(id, edges, text="a report", spans=False, cycle=False):
    types = sorted({t for e in edges for t in e[:2]})
    events = []
    for i, t in enumerate(types):
        evidence = [Pointer(source_id=f"doc-{id}", kind="text_span", start=0, end=1)] if spans else []
        events.append(Event(id=t, type=t, evidence=evidence, origin=None))
    rels = [
        Relation(source_id=a, target_id=b, relation=TemporalRelation(r), label=r, evidence=events[0].evidence)
        for a, b, r in edges
    ]
    if cycle:
        rels.append(Relation(source_id=edges[-1][1], target_id=edges[0][0], relation=TemporalRelation.BEFORE, label="b"))
    return Episode(id=id, time_model=TimeModel.ORDINAL, source_ids=[f"doc-{id}"], events=events, relations=rels)


def text_world(*episodes):
    sources = {f"doc-{e.id}": Source(id=f"doc-{e.id}", media_type="text/plain", text="a report") for e in episodes}
    return TraceDataset(dataset_id="t", domain="test", adapter="none", sources=sources, episodes=list(episodes))


def test_ordinal_reports_without_spans():
    a = report_episode("r1", [("A", "B", "before"), ("B", "C", "before")])
    b = report_episode("r2", [("A", "B", "before"), ("B", "D", "before")])
    v = verdicts(text_world(a, b))
    assert v[Family.COUNTERFACTUAL].status is Status.UNSUPPORTED
    pred = v[Family.PREDICTIVE]
    assert pred.status is Status.DEGRADED
    assert any("partial order" in c for c in pred.caveats)
    assert {r.id: r for r in pred.requirements}["future-withholdable-from-text"].passed == 0
    expl = v[Family.EXPLANATION]
    assert expl.status is Status.DEGRADED and any("share a pattern" in c for c in expl.caveats)
    # "what comes after B?" depends on which report: an episode selector
    assert v[Family.CLARIFICATION].status is Status.DEGRADED


def test_spans_make_ordinal_predictive_fully_supported():
    a = report_episode("r1", [("A", "B", "before"), ("B", "C", "before")], spans=True)
    assert verdicts(text_world(a))[Family.PREDICTIVE].status is Status.SUPPORTED


def test_before_and_overlap_on_one_pair_leave_no_order():
    a = report_episode("r1", [("A", "B", "before"), ("B", "C", "before"), ("A", "B", "overlap")])
    pred = verdicts(text_world(a))[Family.PREDICTIVE]
    assert pred.status is Status.UNSUPPORTED
    assert "both before and alongside" in {r.id: r for r in pred.requirements}["consistent-order"].example_failure


def test_cycles_exclude_episodes_from_predictive():
    a = report_episode("r1", [("A", "B", "before"), ("B", "C", "before")], cycle=True)
    b = report_episode("r2", [("A", "B", "before")])
    pred = verdicts(text_world(a, b))[Family.PREDICTIVE]
    assert (pred.eligible_episodes, pred.total_episodes) == (1, 2)
    assert "cycle" in {r.id: r for r in pred.requirements}["consistent-order"].example_failure


def test_structural_errors_block_the_report():
    bad = run("base", [0, 1, 2, 3, 4])
    bad.observations[0].entity_id = "ghost"
    with pytest.raises(NotReadyForGate2):
        build_report(world(bad))


def test_contract_spec_is_plain_data_for_every_family():
    spec = contract_spec()
    assert {s["family"] for s in spec} == {f.value for f in Family}
    assert all(s["unlock"] and s["description"] for s in spec)


# ---------------------------------------------------------------- real bundles

EXPECTED = {
    "chronocti-eval": {
        "direct": "supported_with_caveats",
        "predictive": "supported_with_caveats",
        "counterfactual": "not_supported",
        "explanation": "supported_with_caveats",
        "clarification": "supported_with_caveats",
    },
    "simphysqa-examples": {
        "direct": "supported",
        "predictive": "supported",
        "counterfactual": "not_supported",
        "explanation": "not_supported",
        "clarification": "supported",
    },
    "simphysqa-spq02-pairs": {f.value: "supported" for f in Family},
    "simglucose-t1d": {f.value: "supported" for f in Family},
    "h2-sim-events": {f.value: "supported" for f in Family},
}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_real_bundle_verdicts(name):
    path = BUNDLES / name
    if not path.is_dir():
        pytest.skip(f"bundle {name} not built")
    assert status(ingest(path).dataset) == EXPECTED[name]
