import pytest
from pydantic import ValidationError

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
    VariantLink,
    validate_dataset,
)
from traceforge.trace.validate import json_pointer_get


def codes(findings):
    return sorted(f.code for f in findings)


def dataset(*episodes, sources=None):
    return TraceDataset(dataset_id="d", domain="test", adapter="none", episodes=list(episodes), sources=sources or {})


def physics_episode(**overrides):
    fields = dict(
        id="run-1",
        time_model=TimeModel.CONTINUOUS,
        time_unit="s",
        source_ids=["rec-1"],
        entities=[Entity(id="payload", kind="payload")],
        steps=[Step(id="s0", index=0, t=0.0), Step(id="s1", index=1, t=0.1)],
        observations=[
            Observation(
                id="o1",
                entity_id="payload",
                quantity="swing_angle",
                value=0.12,
                unit="rad",
                step_id="s1",
                evidence=[Pointer(source_id="rec-1", kind="json_pointer", path="/states/1/angle")],
            )
        ],
        events=[Event(id="push", type="push", role=EventRole.INTERVENTION, scheduled=True, step_id="s1")],
    )
    fields.update(overrides)
    return Episode(**fields)


RECORD = Source(id="rec-1", media_type="application/json", data={"states": [{"angle": 0.0}, {"angle": 0.12}]})


def test_physics_style_episode_is_clean():
    assert validate_dataset(dataset(physics_episode(), sources={"rec-1": RECORD})) == []


def test_pointer_requires_fields_for_its_kind():
    with pytest.raises(ValidationError):
        Pointer(source_id="x", kind="text_span", start=0)
    with pytest.raises(ValidationError):
        Pointer(source_id="x", kind="json_pointer")
    with pytest.raises(ValidationError):
        Pointer(source_id="x", kind="table_cell")


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        Step(id="s", index=0, time=1.0)


def test_dangling_references_are_errors():
    ep = physics_episode(
        observations=[Observation(id="o1", entity_id="ghost", quantity="q", value=1, step_id="s9")],
        relations=[Relation(source_id="push", target_id="nope", relation=TemporalRelation.BEFORE, label="b")],
    )
    found = codes(validate_dataset(dataset(ep, sources={"rec-1": RECORD})))
    assert found == ["unknown-entity", "unknown-event", "unknown-step"]


def test_continuous_time_needs_values_and_order():
    ep = physics_episode(steps=[Step(id="s0", index=0, t=0.5), Step(id="s1", index=1, t=0.1)])
    assert "time-not-monotone" in codes(validate_dataset(dataset(ep, sources={"rec-1": RECORD})))
    ep = physics_episode(steps=[Step(id="s0", index=0), Step(id="s1", index=1, t=0.1)])
    assert "missing-time" in codes(validate_dataset(dataset(ep, sources={"rec-1": RECORD})))


def test_unresolvable_pointers_are_errors():
    ep = physics_episode(
        observations=[
            Observation(
                id="o1",
                entity_id="payload",
                quantity="q",
                value=1,
                evidence=[
                    Pointer(source_id="rec-1", kind="json_pointer", path="/states/7/angle"),
                    Pointer(source_id="doc", kind="text_span", start=3, end=99),
                ],
            )
        ]
    )
    sources = {"rec-1": RECORD, "doc": Source(id="doc", media_type="text/plain", text="short text")}
    assert codes(validate_dataset(dataset(ep, sources=sources))) == ["bad-pointer", "bad-pointer"]


def test_before_cycle_is_a_warning_not_an_error():
    events = [Event(id=x, type=x) for x in "abc"]
    rels = [
        Relation(source_id=s, target_id=t, relation=TemporalRelation.BEFORE, label="NEXT")
        for s, t in [("a", "b"), ("b", "c"), ("c", "a")]
    ]
    ep = Episode(id="r", time_model=TimeModel.ORDINAL, events=events, relations=rels)
    (finding,) = validate_dataset(dataset(ep))
    assert finding.code == "before-cycle" and finding.severity == "warning"
    assert "a -> b -> c -> a" in finding.message


def test_overlap_relations_do_not_count_as_cycles():
    events = [Event(id=x, type=x) for x in "ab"]
    rels = [
        Relation(source_id="a", target_id="b", relation=TemporalRelation.BEFORE, label="NEXT"),
        Relation(source_id="b", target_id="a", relation=TemporalRelation.OVERLAP, label="OVERLAP"),
    ]
    ep = Episode(id="r", time_model=TimeModel.ORDINAL, events=events, relations=rels)
    assert validate_dataset(dataset(ep)) == []


def test_variant_must_omit_a_real_intervention():
    base = physics_episode()
    good = physics_episode(id="run-1-nopush", variant_of=VariantLink(of_episode_id="run-1", omitted_intervention_id="push"))
    bad = physics_episode(id="run-1-bad", variant_of=VariantLink(of_episode_id="run-1", omitted_intervention_id="o1"))
    found = validate_dataset(dataset(base, good, bad, sources={"rec-1": RECORD}))
    assert [(f.episode_id, f.code) for f in found] == [("run-1-bad", "bad-variant-intervention")]


def test_json_pointer_escapes():
    doc = {"a/b": {"~k": [10, 20]}}
    assert json_pointer_get(doc, "/a~1b/~0k/1") == 20
    with pytest.raises(ValueError):
        json_pointer_get(doc, "a")


def test_dataset_round_trips_through_json():
    ds = dataset(physics_episode(), sources={"rec-1": RECORD})
    again = TraceDataset.model_validate_json(ds.model_dump_json())
    assert again == ds
