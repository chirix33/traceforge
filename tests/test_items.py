import copy
import json
import math
import re

import pytest

from test_chronocti_adapter import make_bundle as make_cti_bundle
from test_describe import TEMPLATE, frozen_run, pipeline  # noqa: F401  (fixture)
from test_freeze import approve_all, frozen
from test_run import BY, CONSISTENT_ROWS, sim_bundle
from test_simphysqa_adapter import DRIVING, alternative_of
from traceforge.adapters.simphysqa import _tolerances
from traceforge.capability import Family, Status, build_report
from traceforge.freeze import fact_index, public_views
from traceforge.items import (
    ITEMS_VERSION,
    FactRef,
    ItemLeak,
    ItemOptions,
    ItemSet,
    ItemsMismatch,
    Tolerance,
    audit_item,
    build_items,
    disjoint,
    distance,
    public_record,
    render_item,
    verify_items,
)
from traceforge.items.build import _Env
from traceforge.ingest import ingest
from traceforge.run import DataChanged, InvalidTransition, RunState
from traceforge.run.__main__ import main as cli
from traceforge.trace import Entity, Episode, Event, Observation, Relation, Step, TemporalRelation, TimeModel, TraceDataset
from traceforge.trace.display import number


def build(ds, families=None, options=None):
    decision, _ = approve_all(build_report(ds), ds, families)
    plan, seal = frozen(ds, families)
    views = public_views(ds, plan)
    statuses = {a.family: a.status for a in decision.approved}
    items = build_items(ds, plan, seal, views, statuses, "lang", None, options or ItemOptions())
    return items, (ds, plan, seal, views, statuses)


def of(items, family, kind=None):
    return [i for i in items.items if i.family is family and (kind is None or i.kind == kind)]


def write_pair_bundle(root, mutate=None):
    """The real driving record and a matched alternative whose later states ``mutate`` may change."""
    root.mkdir()
    alt = alternative_of(DRIVING)
    if mutate:
        mutate(alt)
    (root / "records.jsonl").write_text("\n".join(json.dumps(r) for r in (DRIVING, alt)), encoding="utf-8")
    pair = {"alternative_sample_id": alt["sample_id"], "parent_sample_id": DRIVING["sample_id"], "omitted_event_id": DRIVING["input"]["known_events"][0]["event_id"]}
    (root / "pairs.json").write_text(json.dumps([pair]), encoding="utf-8")
    manifest = {
        "manifest_version": "1",
        "dataset_id": "sim",
        "domain": "physics_simulation",
        "adapter": "simphysqa",
        "tables": [{"id": "records", "path": "records.jsonl"}, {"id": "pairs", "path": "pairs.json"}],
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def faster_at_horizon(alt):
    last = alt["reference"]["states"][-1]
    for m in last["measurements"]:
        if (m["entity_id"], m["name"]) == ("car", "forward_velocity"):
            m["value"] += 1.0


@pytest.fixture
def driving(tmp_path):
    ds = ingest(write_pair_bundle(tmp_path / "b", faster_at_horizon)).dataset
    return build(ds)


# ------------------------------------------------------------------ scoring geometry


def test_distances_and_disjoint_acceptance_regions():
    assert distance(1.0, 1.5, "absolute") == 0.5
    assert distance([0, 0, 0], [3, 4, 0], "euclidean") == 5.0
    q = [0.0, 0.0, 0.0, 1.0]
    assert distance(q, [-x for x in q], "rotation_angle") == 0.0  # q and -q are one rotation
    quarter = [0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)]
    assert distance(q, quarter, "rotation_angle") == pytest.approx(math.pi / 2)
    assert distance(True, False, "absolute") is None and distance([1, 2], [1, 2, 3], "euclidean") is None
    tol = Tolerance(metric="absolute", absolute=0.1)
    assert disjoint(0.0, 0.3, tol)[0] and not disjoint(0.0, 0.2, tol)[0]  # strictly greater than r1 + r2
    ok, sep, radii = disjoint(0.0, 0.15, tol)
    assert not ok and sep == 0.15 and radii == [0.1, 0.1]  # one tolerance apart is not enough
    rel = Tolerance(metric="absolute", relative=0.5)
    assert disjoint(1.0, 2.0, rel) == (False, 1.0, [0.5, 1.0])
    exact = Tolerance(metric="exact")
    assert disjoint(True, False, exact)[0] and not disjoint(True, True, exact)[0]
    assert disjoint(["a"], ["a", "b"], exact)[0] and not disjoint(["b", "a"], ["a", "b"], exact)[0]
    assert disjoint([], ["a"], exact)[0]


def test_adapter_exposes_the_source_tolerances(tmp_path):
    ep = ingest(sim_bundle(tmp_path / "b", with_pair=False)).dataset.episodes[0]
    hints = {(h["entity"], h["quantity"]): h for h in ep.metadata["answer_tolerances"]}
    assert hints[("car", "forward_velocity")] == {
        "entity": "car", "quantity": "forward_velocity", "unit": "m/s", "frame": "world", "metric": "absolute", "absolute": 0.02, "relative": 0.0
    }
    assert hints[("car", "stopped_by_T")]["metric"] == "exact"
    member = {"input": {"answer_spec": [
        {"entity_id": "block_1", "quantity": "orientation", "answer_type": "vector", "absolute_tolerance": 0.01, "relative_tolerance": 0.0},
        {"entity_id": "block_1", "quantity": "position", "answer_type": "vector", "absolute_tolerance": 0.01, "relative_tolerance": 0.0},
    ]}}
    assert [h["metric"] for h in _tolerances([member])] == ["rotation_angle", "euclidean"]


# ------------------------------------------------------------------ timed: real driving record + matched alternative


def test_direct_reads_the_latest_public_reading_exactly(driving):
    items, (ds, plan, _, views, _) = driving
    (item,) = of(items, Family.DIRECT)
    ep = ds.episodes[0]
    cut = plan.episodes[0].cutoff
    o = next(o for o in ep.observations if (o.entity_id, o.quantity, o.step_id) == ("car", "forward_velocity", cut.step_id))
    assert item.kind == "observation-readout" and item.split == "development"
    assert item.private.answer == o.value and item.private.answer_facts == [FactRef(episode_id=ep.id, key=f"observation:{o.id}")]
    spec = item.public.answer_spec
    assert (spec.answer_type, spec.unit, spec.frame, spec.tolerance_origin) == ("number", "m/s", "world", "exact-readout")
    assert spec.tolerance == Tolerance(metric="absolute")
    assert item.public.question == "At the observed time 0.2 s, what is the forward_velocity of car (m/s, world frame)?"
    assert all(b.key in fact_index(views[ep.id].episode) for b in item.public.bindings)
    assert item.quality.answer_evidence == "source" and item.quality.family_status is Status.SUPPORTED


def test_predictive_holds_back_the_answer_and_names_only_the_time(driving):
    items, (ds, plan, seal, views, _) = driving
    (item,) = of(items, Family.PREDICTIVE)
    ep = ds.episodes[0]
    last = max(ep.steps, key=lambda s: s.t)
    o = next(o for o in ep.observations if (o.entity_id, o.quantity, o.step_id) == ("car", "forward_velocity", last.id))
    assert item.private.answer == o.value and last.t == 2.0
    (fact,) = item.private.answer_facts
    sealed = next(s for s in seal.episodes if s.episode_id == ep.id)
    assert fact.key in sealed.private_keys and fact.key not in fact_index(views[ep.id].episode)
    assert [d.fact.key for d in item.public.disclosed] == [f"step:{last.id}"]
    assert item.public.answer_spec.tolerance == Tolerance(metric="absolute", absolute=0.02)
    assert item.public.answer_spec.tolerance_origin == "source"
    assert number(o.value) not in item.public.question and "observed up to 0.2 s" in item.public.question


def test_counterfactual_reads_the_matched_alternative(driving):
    items, (ds, plan, seal, _, _) = driving
    (item,) = of(items, Family.COUNTERFACTUAL)
    base, alt = ds.episodes
    (fact,) = item.private.answer_facts
    assert fact.episode_id == alt.id and plan.reserved[alt.id] == base.id
    alt_reading = next(o for o in alt.observations if f"observation:{o.id}" == fact.key)
    base_reading = next(o for o in base.observations if (o.entity_id, o.quantity, o.step_id) == (alt_reading.entity_id, alt_reading.quantity, alt_reading.step_id))
    assert item.private.answer == alt_reading.value == base_reading.value + 1.0  # the omission run, not the observed one
    assert item.private.derivation["onset"] < 2.0 == item.private.derivation["latest_target"]
    assert "the declared scheduled intervention (starting at 0.459 s) were omitted" in item.public.question
    assert [b.key for b in item.public.bindings][0] == f"event:{item.private.derivation['omitted_intervention_id']}"
    assert {d.fact.key.split(":")[0] for d in item.public.disclosed} == {"step"}


def shifted_at_horizon(alt):
    """Every scalar reading of the alternative's last state, not only the one a counterfactual asks about."""
    for m in alt["reference"]["states"][-1]["measurements"]:
        if isinstance(m["value"], (int, float)) and not isinstance(m["value"], bool):
            m["value"] += 1.0


def test_explanation_supplies_both_readings_and_bounds_its_claims(tmp_path):
    ds = ingest(write_pair_bundle(tmp_path / "b", shifted_at_horizon)).dataset
    items, _ = build(ds)
    (item,) = of(items, Family.EXPLANATION)
    assert item.kind == "matched-comparison"
    base, alt = item.public.supplied
    assert alt.value == base.value + 1.0 and base.time == alt.time
    # never what another item holds back, and preferably a series no other item asks about
    asked = {tuple(i.private.derivation["series"]) for i in items.items if i.family in (Family.PREDICTIVE, Family.COUNTERFACTUAL)}
    assert asked == {("car", "forward_velocity")} and (base.entity, base.quantity) not in asked
    assert {d.fact.episode_id for d in item.public.disclosed} == {e.id for e in ds.episodes}  # both readings disclosed on purpose
    kinds = [c.kind for c in item.private.claims]
    assert kinds == ["declared_change", "fixed_conditions", "matched_outcome", "supported_interpretation", "remaining_uncertainty"]
    claims = {c.kind: c.text for c in item.private.claims}
    assert "outside the dataset's tolerance of 0.01" in claims["supported_interpretation"]
    assert "agree on all" in claims["fixed_conditions"] and "does not show how the intervention acts" in claims["remaining_uncertainty"]
    assert all(c.bindings for c in item.private.claims)


def test_identical_matched_readings_are_not_read_as_no_effect(tmp_path):
    items, _ = build(ingest(write_pair_bundle(tmp_path / "b")).dataset)
    (item,) = of(items, Family.EXPLANATION)
    text = next(c.text for c in item.private.claims if c.kind == "supported_interpretation")
    assert text.startswith("Both runs give the same value") and "does not show the runs are alike" in text


def test_clarification_uses_a_declared_tolerance_first(driving):
    items, (ds, *_rest) = driving
    (item,) = of(items, Family.CLARIFICATION)
    assert item.kind == "withheld-time"  # wheel angles differ, but only exactly: undeclared candidates come later
    p = item.private
    assert p.certificate.tolerance_origin == "source" and p.certificate.separation > sum(p.certificate.radii)
    assert [c.value for c in p.completions] == [0.0, 0.2] and p.resolved == 0
    assert p.withheld.selector == "time" and p.withheld.reference_question.startswith("At which observed time")
    assert "time" not in item.public.question and item.public.clarification.instruction.startswith("Do not answer yet")
    assert all(f.key in fact_index(ds.episodes[0]) for c in p.completions for f in c.answer_facts)


# ------------------------------------------------------------------ timed: hand-made entities and tolerances


def two_entities(hints=True):
    steps = [Step(id=f"s{i}", index=i, t=float(i)) for i in range(5)]
    obs = []
    for i in range(5):
        obs += [
            Observation(id=f"a{i}", entity_id="a", quantity="x", value=float(i), unit="m", step_id=f"s{i}"),
            Observation(id=f"b{i}", entity_id="b", quantity="x", value=i + 0.05, unit="m", step_id=f"s{i}"),  # within tolerance of a
            Observation(id=f"c{i}", entity_id="c", quantity="z", value=float(i), step_id=f"s{i}"),
            Observation(id=f"d{i}", entity_id="d", quantity="z", value=i + 1e-9, step_id=f"s{i}"),
        ]
    obs.append(Observation(id="mass", entity_id="a", quantity="mass", value=2.0, unit="kg"))
    meta = {"answer_tolerances": [{"entity": e, "quantity": "x", "metric": "absolute", "absolute": 0.1, "relative": 0.0} for e in "ab"]} if hints else {}
    ep = Episode(
        id="e1", time_model=TimeModel.CONTINUOUS, time_unit="s", split="train", entities=[Entity(id=x, kind="thing") for x in "abcd"],
        steps=steps, observations=obs, declared_cutoff_step_id="s2", metadata=meta,
    )
    return TraceDataset(dataset_id="t", domain="test", adapter="none", episodes=[ep])


def test_clarification_never_certifies_answers_within_tolerance():
    items, _ = build(two_entities(), families={Family.CLARIFICATION}, options=ItemOptions(max_per_episode=10))
    kinds = [(i.kind, i.private.certificate.tolerance_origin) for i in items.items]
    # a and b differ by 0.05 m, inside both 0.1 m radii: no withheld-entity item for x
    assert not any(i.kind == "withheld-entity" and i.public.answer_spec.unit == "m" for i in items.items)
    assert kinds[0] == ("withheld-time", "source")
    undeclared = [i for i in items.items if i.private.certificate.tolerance_origin == "undeclared"]
    assert undeclared and kinds.index(("withheld-time", "source")) < items.items.index(undeclared[0])
    entity = next(i for i in undeclared if i.kind == "withheld-entity")
    assert entity.private.withheld.options == ["c", "d"] and "disjoint only under exact comparison" in entity.private.certificate.statement
    assert entity.public.question == "At the observed time 4 s, what is the z?"  # names neither candidate
    assert any("declares no tolerance" in n for n in entity.quality.notes)


def test_without_a_cutoff_everything_is_read_from_the_public_record():
    items, (ds, plan, *_r) = build(two_entities(), families={Family.DIRECT, Family.CLARIFICATION})
    assert plan.episodes[0].cutoff.rule.value == "none"
    (direct,) = of(items, Family.DIRECT)
    assert direct.public.question.startswith("At the observed time 4 s") and direct.private.answer == 4.0


def test_more_items_per_episode_follow_the_same_order():
    one, _ = build(two_entities(), families={Family.DIRECT})
    many, _ = build(two_entities(), families={Family.DIRECT}, options=ItemOptions(max_per_episode=10))
    assert many.items[0] == one.items[0]
    assert [i.kind for i in many.items].count("property-readout") == 1
    assert len({i.item_id for i in many.items}) == len(many.items)


# ------------------------------------------------------------------ order-only


def ordinal(eid, edges, split="train", isolated=()):
    names = sorted({x for e in edges for x in e[:2]} | set(isolated))
    events = [Event(id=n, type=n) for n in names]
    rels = [Relation(source_id=a, target_id=b, relation=TemporalRelation(r), label=r.upper()) for a, b, r in edges]
    return Episode(id=eid, time_model=TimeModel.ORDINAL, split=split, events=events, relations=rels)


def dataset(*episodes, vocabulary=None):
    return TraceDataset(dataset_id="o", domain="test", adapter="none", episodes=list(episodes), vocabulary=vocabulary or {})


def test_next_events_are_the_unshown_groups_linked_from_the_shown_part():
    # groups in time order: A, {B, C}, D, E, {F, G}; the freeze cuts after A, {B, C}
    ep = ordinal("r", [("A", "B", "before"), ("B", "C", "overlap"), ("A", "D", "before"), ("D", "E", "before"), ("F", "G", "overlap")])
    items, (ds, plan, seal, views, _) = build(dataset(ep), families={Family.PREDICTIVE})
    assert plan.episodes[0].cutoff.position == 2.0
    (item,) = items.items
    assert item.kind == "next-events" and item.private.answer == ["D"]  # E follows D; F, G have no stated order
    assert {f.key for f in item.private.answer_facts} == {"event:D", "relation:A->D:before:BEFORE"}
    sealed = set(next(s for s in seal.episodes if s.episode_id == "r").private_keys)
    assert {f.key for f in item.private.answer_facts} <= sealed
    assert item.private.derivation["unlinked_groups"] == 1 and "1 unshown event groups" in item.quality.notes[0]
    assert any("partial order" in c for c in item.quality.caveats)
    assert item.public.bindings == [] and item.public.answer_spec.answer_type == "set"


def test_next_events_names_the_shown_events_and_explains_its_reference():
    # Dr. Rahman's Gate 3 finding (2026-11-23): the reviewer must see which events lie past the cut
    ep = ordinal("r", [("A", "B", "before"), ("B", "C", "overlap"), ("A", "D", "before"), ("D", "E", "before"), ("F", "G", "overlap")])
    (item,) = build(dataset(ep), families={Family.PREDICTIVE})[0].items
    q = item.public.question
    assert "The events shown before the cut are: A, B, C." in q and "(1)" in q and "(2)" in q
    assert not re.search(r"\b[DEFG]\b", q)  # nothing held back is named in the question
    text = item.private.answer_text
    assert text.startswith("Answer: D.") and "Held back after the cut: D, E, F, G." in text
    assert "stated to come after A (shown)" in text and "Not next: E, stated to come after D (held back)." in text
    assert "Not next: F, G; the source states no order" in text
    d = item.private.derivation
    assert d["shown"] == ["A", "B", "C"] and d["held_back"] == ["D", "E", "F", "G"] and d["unlinked"] == ["F", "G"]


def test_a_linked_event_behind_a_held_back_one_is_explained_and_cited():
    # C follows shown A, but also held-back E, so it is not next; the relation that keeps it out is cited
    ep = ordinal("r", [("A", "B", "before"), ("A", "C", "before"), ("A", "D", "before"), ("E", "C", "before"), ("B", "F", "before")])
    items, (_, plan, seal, *_r) = build(dataset(ep), families={Family.PREDICTIVE})
    (item,) = items.items
    assert item.private.answer == ["F"] and item.private.derivation["linked_but_after_held_back"] == ["C"]
    assert "Not next: C. It is stated to come after A (shown), but also after E (held back)." in item.private.answer_text
    keys = {f.key for f in item.private.answer_facts}
    assert "relation:E->C:before:BEFORE" in keys
    assert keys <= set(next(s for s in seal.episodes if s.episode_id == "r").private_keys)


def test_no_next_events_when_an_unshown_event_comes_first():
    # cut after A; C follows A but also B, which nothing ties to A
    ep = ordinal("r", [("A", "C", "before"), ("B", "C", "before")])
    items, (_, plan, *_r) = build(dataset(ep), families={Family.PREDICTIVE})
    assert plan.episodes[0].cutoff.position == 1.0
    assert items.items == [] and "no unshown event is stated to come after" in items.skipped[0].reason


def test_relation_readout_prefers_unconflicted_pairs_and_reads_direction():
    ep = ordinal("r", [("X", "Y", "before"), ("Y", "Z", "overlap"), ("Y", "Z", "before"), ("W", "V", "before"), ("V", "W", "before")])
    vocab = {"X": "Ex", "Y": "Why"}
    items, _ = build(dataset(ep, vocabulary=vocab), families={Family.DIRECT}, options=ItemOptions(max_per_episode=10))
    readouts = of(items, Family.DIRECT, "relation-readout")
    first = readouts[0]
    assert first.public.question == "According to the source, how is Ex related in time to Why?"
    assert first.private.answer == "before" and first.public.answer_spec.answer_type == "category"
    assert first.public.answer_spec.options == ["before", "after", "overlap", "concurrent", "unrelated"]
    answers = {tuple(i.private.answer) for i in readouts if isinstance(i.private.answer, list)}
    assert answers == {("before", "overlap"), ("before", "after")}  # conflicts last, both labels kept
    assert all(i.quality.answer_evidence == "labels-only" and "answers-bound-to-source" in i.quality.weaknesses for i in readouts)
    assert of(items, Family.DIRECT, "event-set-readout")[0].private.answer == ["V", "W", "X", "Y", "Z"]


def three_reports():
    return dataset(
        ordinal("r1", [("A", "B", "before"), ("B", "C", "before")]),
        ordinal("r2", [("A", "B", "before"), ("A", "D", "before")]),
        ordinal("r3", [("A", "B", "before"), ("A", "E", "before")], split="eval"),
        ordinal("r4", [("Q", "R", "before")]),
        vocabulary={"A": "Alpha", "B": "Beta"},
    )


def test_pattern_explanation_stays_in_split_and_says_what_differs():
    items, _ = build(three_reports(), families={Family.EXPLANATION})
    item = next(i for i in items.items if i.episode_id == "r1")
    assert item.kind == "pattern-comparison" and item.public.context_episode_ids == ["r1", "r2"]
    claims = {c.kind: c.text for c in item.private.claims}
    assert claims["shared_pattern"] == "Both episodes record that Alpha (A) occurs before Beta (B)."
    assert claims["only_in_episode"] == "Only episode r1 records: Beta (B) occurs before C."
    assert claims["only_in_partner"] == "Only episode r2 records: Alpha (A) occurs before D."
    assert "not why" in claims["remaining_uncertainty"] and "Do not explain why" in item.public.question
    skipped = {s.episode_id: s.reason for s in items.skipped}
    assert "r3" in skipped and "same split" in skipped["r3"]  # r3 shares the pattern only across splits


def test_withheld_episode_completions_have_different_answer_sets():
    items, _ = build(three_reports(), families={Family.CLARIFICATION})
    item = next(i for i in items.items if i.episode_id == "r1")
    assert item.kind == "withheld-episode" and item.private.withheld.options == ["r1", "r2"]
    assert item.public.question == "Which event types does the source state come after Alpha (A)?"
    assert [(c.value, c.answer) for c in item.private.completions] == [("r1", ["B"]), ("r2", ["B", "D"])]
    assert item.private.certificate.metric == "exact" and "{B} vs {B, D}" in item.private.certificate.statement
    assert {b.key for b in item.public.bindings} == {"event:A"} and {b.episode_id for b in item.public.bindings} == {"r1", "r2"}
    assert "r3" in {s.episode_id for s in items.skipped}


def test_cut_episodes_compare_only_the_relations_shown():
    # both reports are cut after A, B (predictive): later relations are held back from the comparison
    r1 = ordinal("r1", [("A", "B", "before"), ("B", "C", "before"), ("C", "D", "before"), ("D", "E", "before")])
    r2 = ordinal("r2", [("A", "B", "before"), ("B", "C", "before"), ("C", "F", "before"), ("F", "G", "before")])
    items, (_, plan, *_r) = build(dataset(r1, r2), families={Family.PREDICTIVE, Family.EXPLANATION})
    assert {fe.cutoff.position for fe in plan.episodes} == {2.0}
    item = next(i for i in of(items, Family.EXPLANATION) if i.episode_id == "r1")
    claims = {c.kind: c.text for c in item.private.claims}
    assert claims["only_in_episode"] == "Of the relations shown, episode r1 records no other relation involving A or B."
    assert "held back from either episode are not compared" in claims["remaining_uncertainty"]
    assert "relations shown for the two episodes" in item.public.question


def flags():
    """Two entities with an undeclared Boolean that differs and an undeclared float that differs."""
    steps = [Step(id=f"s{i}", index=i, t=float(i)) for i in range(3)]
    obs = []
    for i in range(3):
        obs += [
            Observation(id=f"p{i}", entity_id="p", quantity="contact", value=True, step_id=f"s{i}"),
            Observation(id=f"q{i}", entity_id="q", quantity="contact", value=False, step_id=f"s{i}"),
            Observation(id=f"pv{i}", entity_id="p", quantity="v", value=float(i), step_id=f"s{i}"),
            Observation(id=f"qv{i}", entity_id="q", quantity="v", value=i + 0.5, step_id=f"s{i}"),
        ]
    ep = Episode(id="e1", time_model=TimeModel.CONTINUOUS, time_unit="s", split="train", entities=[Entity(id=x, kind="thing") for x in "pq"], steps=steps, observations=obs)
    return TraceDataset(dataset_id="f", domain="test", adapter="none", episodes=[ep])


def test_flags_are_compared_exactly_by_nature_so_they_come_first():
    items, _ = build(flags(), families={Family.CLARIFICATION}, options=ItemOptions(max_per_episode=10))
    first = items.items[0]
    assert first.kind == "withheld-entity" and first.private.certificate.metric == "exact"
    assert [c.answer for c in first.private.completions] == [True, False]
    assert not any("declares no tolerance" in n for n in first.quality.notes)
    later = [i for i in items.items if i.private.certificate.metric != "exact"]
    assert later and all(any("declares no tolerance" in n for n in i.quality.notes) for i in later)


def test_clarification_public_part_never_says_what_is_withheld(driving):
    sets = [driving[0], build(two_entities(), families={Family.CLARIFICATION}, options=ItemOptions(max_per_episode=10))[0], build(three_reports(), families={Family.CLARIFICATION})[0]]
    found = 0
    for items in sets:
        for item in of(items, Family.CLARIFICATION):
            found += 1
            public = json.dumps(item.public.model_dump(mode="json"))
            assert "withheld" not in public and "selector" not in public and "does not say" not in public
            for option in item.private.withheld.options or []:
                assert not re.search(rf"(?<![\w-]){re.escape(option)}(?![\w-])", item.public.question), (option, item.public.question)
    assert found >= 4


# ------------------------------------------------------------------ guarantees


def env_of(parts):
    ds, plan, seal, views, statuses = parts
    return _Env(ds, plan, seal, views, statuses)


def test_audit_refuses_items_that_cross_the_boundary(driving):
    items, parts = driving
    env = env_of(parts)
    assert all(audit_item(i, env) == [] for i in items.items)
    pred = of(items, Family.PREDICTIVE)[0]
    direct = of(items, Family.DIRECT)[0]
    leaked = pred.model_copy(deep=True)
    leaked.public.bindings.append(leaked.private.answer_facts[0])
    assert any("public binding is private" in p for p in audit_item(leaked, env))
    public_answer = pred.model_copy(deep=True)
    public_answer.private.answer_facts = list(direct.private.answer_facts)
    assert any("must be sealed facts" in p for p in audit_item(public_answer, env))
    told = direct.model_copy(deep=True)
    told.public.disclosed = list(pred.public.disclosed)
    assert any("direct may not disclose" in p for p in audit_item(told, env))
    clar = of(items, Family.CLARIFICATION)[0].model_copy(deep=True)
    clar.private.completions = clar.private.completions[:1]
    assert any("two completions" in p for p in audit_item(clar, env))
    stranger = direct.model_copy(deep=True)
    stranger.public.bindings = [FactRef(episode_id="elsewhere", key="step:x")]
    assert any("outside its episodes" in p for p in audit_item(stranger, env))


def test_build_is_deterministic_and_verifiable(driving, tmp_path):
    items, (ds, plan, seal, views, statuses) = driving
    again = build_items(ds, plan, seal, views, statuses, "lang", None, ItemOptions())
    assert again == items and again.digest() == items.digest() and items.version == ITEMS_VERSION
    verify_items(items, ds, plan, seal, views, statuses, "lang")
    changed = items.model_copy(deep=True)
    changed.items[0].private.answer = 0.0
    with pytest.raises(ItemsMismatch, match="differs from its deterministic reconstruction"):
        verify_items(changed, ds, plan, seal, views, statuses, "lang")
    with pytest.raises(ItemsMismatch, match="different event language"):
        verify_items(items, ds, plan, seal, views, statuses, "other")


def test_only_approved_families_get_items(tmp_path):
    ds = ingest(write_pair_bundle(tmp_path / "b")).dataset
    items, _ = build(ds, families={Family.DIRECT, Family.COUNTERFACTUAL})
    assert {i.family for i in items.items} == {Family.DIRECT, Family.COUNTERFACTUAL}


def test_public_record_shows_the_view_but_not_the_answer(driving):
    items, (ds, plan, seal, views, _) = driving
    pred = of(items, Family.PREDICTIVE)[0]
    composed = {eid: _composed(eid) for eid in views}
    record = public_record(pred, views, composed)
    assert "private" not in record and "kind" not in record and record["question"] == pred.public.question
    (ctx,) = record["context"]
    shown = {o["id"] for o in ctx["episode"]["observations"]}
    assert pred.private.answer_facts[0].key.removeprefix("observation:") not in shown
    assert "REFERENCE" not in render_item(pred) and "REFERENCE" in render_item(pred, private=True)


def _composed(eid):
    from traceforge.language.models import ComposedEpisode

    return ComposedEpisode(episode_id=eid, description_set=None, description_status=None, summary=None, units=[])


# ------------------------------------------------------------------ the run


def test_items_need_the_event_language_and_are_kept_per_annotation(pipeline, tmp_path):
    run = frozen_run(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    with pytest.raises(InvalidTransition, match="run language first"):
        pipeline.items(run.id)
    pipeline.language(run.id)
    run, items = pipeline.items(run.id, actor=BY)
    sid = ItemOptions().set_id(None)
    assert run.item_sets == {sid: items.digest()} and run.state is RunState.FROZEN
    assert run.history[-1].kind == "items-built" and run.history[-1].detail["items"] == len(items.items)
    again_run, again = pipeline.items(run.id)
    assert again == items and len(again_run.history) == len(run.history)  # verified, not rebuilt
    assert pipeline.item_set(run.id, sid) == items

    pipeline.describe(run.id, TEMPLATE.model_copy(update={"limit": 1}), actor=BY)
    set_id = next(iter(pipeline.descriptions(run.id)))
    with pytest.raises(InvalidTransition, match="covers 1 of 2 episodes"):
        pipeline.items(run.id, set_id)
    pipeline.describe(run.id, TEMPLATE, actor=BY)
    run, described = pipeline.items(run.id, set_id)
    assert described.description_set == set_id and len(run.item_sets) == 2
    assert [i.item_id for i in described.items] == [i.item_id for i in items.items]

    path = pipeline.store._artifact_path(run.id, run.attempt, sid)
    stored = ItemSet.model_validate_json(path.read_text(encoding="utf-8"))
    stored.items[0].public.question = "tampered"
    path.write_text(stored.model_dump_json(), encoding="utf-8")
    with pytest.raises(InvalidTransition, match="does not match the digest"):
        pipeline.item_set(run.id, sid)


def test_items_made_before_a_language_rebuild_are_rebuilt_not_stuck(pipeline, tmp_path):
    run = frozen_run(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    pipeline.language(run.id)
    run, items = pipeline.items(run.id, actor=BY)
    sid = ItemOptions().set_id(None)
    path = pipeline.store._artifact_path(run.id, run.attempt, sid)
    path.write_text(items.model_copy(update={"language_digest": "an-earlier-layer"}).model_dump_json(), encoding="utf-8")
    run, again = pipeline.items(run.id, actor=BY)
    assert again == items and run.history[-1].kind == "items-rebuilt"
    assert "earlier event language" in run.history[-1].detail["previous_version"]
    assert pipeline.item_set(run.id, sid) == items


def test_changed_data_sends_the_run_back_and_resubmission_clears_items(pipeline, tmp_path):
    bundle = make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS)
    run = frozen_run(pipeline, bundle)
    pipeline.language(run.id)
    pipeline.items(run.id)
    (bundle / "reports" / "r-1.md").write_text("changed", encoding="utf-8")
    with pytest.raises(DataChanged):
        pipeline.items(run.id)
    assert pipeline.store.load(run.id).state is RunState.NEEDS_REVISION
    run = pipeline.resubmit(run.id, bundle, actor=BY)
    assert run.item_sets == {} and run.state is RunState.INGESTED


def test_cli_builds_and_shows_items(pipeline, tmp_path, capsys):
    run = frozen_run(pipeline, write_pair_bundle(tmp_path / "b", faster_at_horizon))
    runs = ["--runs", str(pipeline.store.root)]
    assert cli([*runs, "language", run.id]) == 0
    assert cli([*runs, "items", run.id, "--by", BY]) == 0
    out = capsys.readouterr().out
    sid = ItemOptions().set_id(None)
    assert f"item set {sid}: 5 items" in out and "predictive" in out
    assert cli([*runs, "show-items", run.id, sid, "--family", "counterfactual", "--private"]) == 0
    out = capsys.readouterr().out
    assert "REFERENCE: With the declared scheduled intervention omitted" in out
    assert cli([*runs, "show-items", run.id, sid, "--family", "predictive", "--record"]) == 0
    (record,) = json.loads(capsys.readouterr().out)
    assert record["family"] == "predictive" and record["context"][0]["annotation"]["episode_id"] == run_episode(pipeline, run)
    assert "private" not in record
    assert cli([*runs, "show-items", run.id, "items-000000000000"]) == 2


def run_episode(pipeline, run):
    _, views = pipeline.frozen(run.id)
    return next(iter(views))


def test_a_leaking_builder_is_a_bug_not_a_result(monkeypatch, driving):
    from traceforge.items import build as module

    _, (ds, plan, seal, views, statuses) = driving
    original = module._direct

    def leaky(env, eid, why):
        for item in original(env, eid, why):
            item.public.bindings.append(FactRef(episode_id=eid, key=f"step:{max(env.episodes[eid].steps, key=lambda s: s.t).id}"))
            yield item

    monkeypatch.setitem(module.BUILDERS, Family.DIRECT, leaky)
    with pytest.raises(ItemLeak, match="public binding is private"):
        build_items(ds, plan, seal, views, statuses, "lang", None, ItemOptions())


def test_no_item_may_show_another_items_answer(monkeypatch, driving):
    from traceforge.items import build as module

    items, (ds, plan, seal, views, statuses) = driving
    (cf,) = of(items, Family.COUNTERFACTUAL)
    (ex,) = of(items, Family.EXPLANATION)
    assert not {str(f) for f in cf.private.answer_facts} & {str(s.fact) for s in ex.public.supplied}
    original = module._matched_target
    # the explanation as it was before items 0.3.0: the counterfactual's own target reading
    monkeypatch.setattr(module, "_matched_target", lambda env, eid, p, need_base, avoid=False: original(env, eid, p, need_base))
    with pytest.raises(ItemLeak, match=r"its answer .* is shown by explanation-"):
        build_items(ds, plan, seal, views, statuses, "lang", None, ItemOptions())


def test_an_explanation_with_only_asked_series_uses_another_time(monkeypatch, driving):
    from traceforge.items import build as module

    _, (ds, plan, seal, views, statuses) = driving
    monkeypatch.setattr(module, "_series_order", lambda view: [("car", "forward_velocity")])
    items = build_items(ds, plan, seal, views, statuses, "lang", None, ItemOptions())
    (cf,) = of(items, Family.COUNTERFACTUAL)
    (ex,) = of(items, Family.EXPLANATION)
    assert {(s.entity, s.quantity) for s in ex.public.supplied} == {("car", "forward_velocity")}
    assert ex.public.supplied[0].time < cf.private.derivation["latest_target"]  # an earlier reading, not the answer
    assert module.audit_set(items.items, module._Env(ds, plan, seal, views, statuses)) == []


def test_items_survive_a_json_round_trip(driving):
    items, _ = driving
    assert ItemSet.model_validate_json(items.model_dump_json()) == items
    assert copy.deepcopy(items) == items
