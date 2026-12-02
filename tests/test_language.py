import json

import pytest

from test_chronocti_adapter import make_bundle as make_cti_bundle
from test_describe import TEMPLATE, frozen_run, pipeline  # noqa: F401  (fixture)
from test_run import BY, CONSISTENT_ROWS, sim_bundle, to_report
from traceforge.describe.models import DescriptionOutput, EpisodeDescription, Sentence, UnitSentence
from traceforge.describe.prompt import PROMPT_VERSION
from traceforge.describe.validate import CAUSAL, FUTURE
from traceforge.freeze.models import PublicView
from traceforge.language import LANGUAGE_VERSION, LanguageMismatch, build_language, build_layer, compose, number, verify_layer
from traceforge.run import InvalidTransition, Pipeline, RunStore
from traceforge.run.__main__ import main as cli
from traceforge.trace.model import (
    Episode,
    Event,
    EventRole,
    Pointer,
    Provenance,
    Quantity,
    Relation,
    Step,
    TemporalRelation,
    TimeModel,
)

INTERVENTION = EventRole.INTERVENTION


def view(ep: Episode) -> PublicView:
    return PublicView(episode=ep, texts={})


def timed_episode() -> Episode:
    steps = [Step(id=f"s{i}", index=i, t=float(i)) for i in range(4)]
    events = [
        Event(id="push", type="push", role=INTERVENTION, scheduled=True, entity_ids=["a"], t_start=1.0, t_end=2.0,
              parameters=[Quantity(name="force", value=3.0, unit="N", frame="x")]),
        Event(id="tap", type="tap", entity_ids=["a"], t_start=1.5),  # recorded point between steps
        Event(id="blip", type="blip", role=INTERVENTION, scheduled=True, t_start=2.2, t_end=2.6),  # whole interval in a gap
        Event(id="slide", type="slide", t_start=0.5, t_end=2.5),  # starts and ends between steps
        Event(id="later", type="later", role=INTERVENTION, scheduled=True, entity_ids=["a"], t_start=5.0, t_end=6.0),
        Event(id="vague", type="vague"),  # no timing at all
    ]
    return Episode(id="ep", time_model=TimeModel.CONTINUOUS, time_unit="s", steps=steps, events=events)


def texts(claims):
    return [c.text for c in claims]


def unit(language, unit_id):
    return next(u for u in language.units if u.unit_id == unit_id)


# ------------------------------------------------------------------ display numbers


def test_numbers_use_six_significant_digits_half_even():
    assert number(0.5639000000000001) == "0.5639"
    assert number(1.018955973527567) == "1.01896"
    assert number(1.234565) == "1.23456"  # half-even on the exact decimal of the supplied float
    assert (number(0), number(-0.0), number(3.0), number(2)) == ("0", "0", "3", "2")
    assert number(2.114289073916875e-06) == "0.00000211429"
    assert number(1.5e-9) == "1.5e-9"
    assert (number([0.05, 1.0]), number(True), number("on")) == ("[0.05, 1]", "true", "on")


# ------------------------------------------------------------------ timed episodes


def test_half_open_intervals_and_points_against_every_step():
    lang = build_language(view(timed_episode()), {})
    rel = {(l.event_id, l.step_id): l.relationship for l in lang.step_links}
    # start is inclusive, end exclusive: push [1, 2) is active at 1 s and over at 2 s
    assert [rel[("push", f"s{i}")] for i in range(4)] == ["before", "during", "after", "after"]
    assert [rel[("slide", f"s{i}")] for i in range(4)] == ["before", "during", "during", "after"]
    assert [rel[("tap", f"s{i}")] for i in range(4)] == ["before", "before", "after", "after"]
    assert not any(l.event_id == "vague" for l in lang.step_links)
    between = {(b.event_id, b.step_id): b for b in lang.between_links}
    assert set(between) == {("tap", "s2"), ("blip", "s3"), ("slide", "s1"), ("slide", "s3")}
    assert between[("blip", "s3")].whole_interval and [b.kind for b in between[("blip", "s3")].boundaries] == ["start", "end"]
    assert [(b.kind, b.at) for b in between[("tap", "s2")].boundaries] == [("point", 1.5)]


def test_no_tolerance_in_time_comparison():
    ep = Episode(
        id="e",
        time_model=TimeModel.CONTINUOUS,
        time_unit="s",
        steps=[Step(id="a", index=0, t=0.3), Step(id="b", index=1, t=0.4)],
        events=[Event(id="p", type="p", role=INTERVENTION, scheduled=True, t_start=0.1 + 0.2)],  # 0.30000000000000004
    )
    lang = build_language(view(ep), {})
    assert [l.relationship for l in lang.step_links] == ["before", "after"]  # not "at"
    assert len(lang.between_links) == 1


def test_timed_claims_state_changes_once_and_never_claim_effects():
    lang = build_language(view(timed_episode()), {})
    assert texts(lang.summary)[:2] == [
        "Declared intervention push on a during [1, 2) s: force 3 N (x frame). "
        "A declared schedule alone does not show that it was applied or what effect it had.",
        "Declared intervention push is scheduled active at the observed step 1 s; "
        "timing alone does not show that it was applied or what effect it had.",
    ]
    summary = " ".join(texts(lang.summary))
    assert "Recorded event slide is in progress at 2 observed steps, from 1 s to 2 s." in summary
    assert "Recorded event tap falls between the observed steps at 1 s and 2 s; no step is observed at that time." in summary
    assert "Declared intervention later starts after the last observed step (3 s); no observed step falls inside it." in summary
    assert "Its timing is not given, so no observed step is linked to it." in summary
    assert texts(unit(lang, "s1").claims) == [
        "At this step, declared intervention push becomes scheduled active on a; timing alone does not show that it was applied or what effect it had.",
        "At this step, recorded event slide is in progress.",
        "Between the observed steps at 0 s and 1 s, recorded event slide starts at 0.5 s; no step is observed at that time.",
    ]
    assert texts(unit(lang, "s2").claims) == [
        "The scheduled interval of declared intervention push has ended; this does not show that its effects have ended.",
        "Between the observed steps at 1 s and 2 s, recorded event tap occurs at 1.5 s; no step is observed at that time.",
    ]
    s3 = texts(unit(lang, "s3").claims)
    assert "Between the observed steps at 2 s and 3 s, declared intervention blip is scheduled over [2.2, 2.6) s; no observed step falls inside it." in s3
    assert "Declared intervention later on a has not yet started at this step." in s3
    assert texts(unit(lang, "s0").claims) == []  # nothing changes at the first step
    for claim in lang.claims():
        assert not CAUSAL.search(claim.text) and not FUTURE.search(claim.text), claim.text


def test_an_event_active_from_the_start_is_stated_once():
    ep = timed_episode().model_copy(
        update={"events": [Event(id="c", type="torque", role=EventRole.CONTROL, scheduled=True, entity_ids=["j"], t_start=0.0, t_end=9.0)]}
    )
    lang = build_language(view(ep), {})
    step_claims = [c for u in lang.units for c in u.claims]
    assert texts(step_claims) == [
        "At the first observed step, declared control input torque is already scheduled active on j; "
        "timing alone does not show that it was applied or what effect it had."
    ]
    assert "at every observed step, from 0 s to 3 s" in texts(lang.summary)[1]


def test_shared_names_are_told_apart_by_entity_then_id():
    events = [
        Event(id="c1", type="torque", role=EventRole.CONTROL, entity_ids=["j1"]),
        Event(id="c2", type="torque", role=EventRole.CONTROL, entity_ids=["j2"]),
        Event(id="c3", type="torque", role=EventRole.CONTROL, entity_ids=["j2"]),
    ]
    ep = Episode(id="e", time_model=TimeModel.CONTINUOUS, steps=[Step(id="s", index=0, t=0.0)], events=events)
    descriptions = texts(build_language(view(ep), {"torque": "applied torque"}).summary)
    assert descriptions == [
        "Recorded control input applied torque of j1. Its timing is not given, so no observed step is linked to it.",
        "Recorded control input applied torque of j2 (c2). Its timing is not given, so no observed step is linked to it.",
        "Recorded control input applied torque of j2 (c3). Its timing is not given, so no observed step is linked to it.",
    ]


# ------------------------------------------------------------------ order-only episodes


def ordinal_episode(conflict=False) -> Episode:
    events = [Event(id=x, type=f"T{x}", label=name, entity_ids=["actor"]) for x, name in zip("ABCD", ["Alpha", "Beta", "Gamma", "Delta"])]
    span = Pointer(source_id="doc", kind="text_span", start=0, end=4)
    if conflict:
        relations = [
            Relation(source_id="A", target_id="B", relation=TemporalRelation.BEFORE, label="NEXT"),
            Relation(source_id="A", target_id="B", relation=TemporalRelation.OVERLAP, label="OVERLAP"),
        ]
        events = events[:2]
    else:
        relations = [
            Relation(source_id="A", target_id="B", relation=TemporalRelation.BEFORE, label="NEXT"),
            Relation(source_id="B", target_id="C", relation=TemporalRelation.OVERLAP, label="OVERLAP", evidence=[span]),
            Relation(source_id="A", target_id="C", relation=TemporalRelation.BEFORE, label="linked", provenance=Provenance.DERIVED, evidence=[span]),
            Relation(source_id="A", target_id="D", relation=TemporalRelation.UNRELATED, label="NULL"),
        ]
    return Episode(id="r", time_model=TimeModel.ORDINAL, events=events, relations=relations)


def test_relations_are_restated_where_both_events_have_appeared():
    lang = build_language(view(ordinal_episode()), {"TA": "Alpha", "TB": "Beta", "TC": "Gamma", "TD": "Delta"})
    assert [u.unit_id for u in lang.units] == ["group-1", "group-2"]  # A, then B and C together
    assert texts(unit(lang, "group-1").claims) == ["Recorded event Alpha (TA) involving actor."]
    assert texts(unit(lang, "group-2").claims) == [
        "Recorded event Beta (TB) involving actor.",
        "Recorded event Gamma (TC) involving actor.",
        "Alpha occurs before Beta (source label: NEXT).",
        "Beta overlaps with Gamma (source label: OVERLAP).",
        "Derived link: Alpha occurs before Gamma (source label: linked).",
    ]
    # Delta has no temporal relation, so it and its 'unrelated' annotation stay with the episode
    assert texts(lang.summary) == [
        "2 of 4 order statements rest on the source's annotations alone, with no linked passage of text.",
        "Recorded event Delta (TD) involving actor.",
        "Alpha and Delta are annotated as having no temporal relation (source label: NULL).",
    ]
    assert not any("Gamma" in t and "before" in t and "Beta" in t for t in texts(lang.claims()))  # no transitive claims


def test_conflicting_relations_are_flagged_not_resolved():
    lang = build_language(view(ordinal_episode(conflict=True)), {})
    assert [u.unit_id for u in lang.units] == ["event-1", "event-2"]
    assert texts(lang.summary)[0] == (
        "The relations do not give one consistent order (A is both before and alongside B); "
        "the events are listed without implying a sequence."
    )
    assert texts(unit(lang, "event-2").claims)[-1] == "The source gives Alpha and Beta more than one relation (before, overlap); neither is preferred here."
    conflict = unit(lang, "event-2").claims[-1]
    assert conflict.kind == "relation_conflict" and len(conflict.bindings) == 2


# ------------------------------------------------------------------ verification and composition


def test_verification_rebuilds_and_refuses_any_change():
    views = {"ep": view(timed_episode()), "r": view(ordinal_episode())}
    layer = build_layer(views, {}, "seal")
    verify_layer(views, {}, "seal", layer)
    dump = layer.model_dump(mode="json")
    dump["episodes"]["ep"]["units"][1]["claims"][0]["text"] = "At this step, the push is applied."
    with pytest.raises(LanguageMismatch, match="episode ep differs"):
        verify_layer(views, {}, "seal", type(layer).model_validate(dump))
    with pytest.raises(LanguageMismatch, match="different freeze"):
        verify_layer(views, {}, "other", layer)
    with pytest.raises(LanguageMismatch, match="another version"):
        verify_layer(views, {}, "seal", layer.model_copy(update={"version": "traceforge-event-language/0.0.1"}))
    with pytest.raises(LanguageMismatch, match="different episodes"):
        verify_layer({"ep": views["ep"]}, {}, "seal", layer)


def described(status="accepted"):
    output = DescriptionOutput(
        summary=Sentence(text="The episode runs from 0 s to 3 s.", bindings=["step:s0", "step:s3"]),
        units=[UnitSentence(unit_id="s1", text="At 1 s, nothing is measured.", bindings=["step:s1"])],
    )
    return EpisodeDescription(episode_id="ep", status=status, repaired=False, output=output if status == "accepted" else None, projection_digest="d", attempts=[])


def test_compose_puts_the_model_sentence_first():
    lang = build_language(view(timed_episode()), {})
    c = compose(lang, described(), "desc-x")
    assert c.description_status == "accepted" and c.summary.claims[0].origin == "model"
    s1 = next(u for u in c.units if u.unit_id == "s1")
    assert s1.text.startswith("At 1 s, nothing is measured. At this step, declared intervention push becomes")
    assert [x.origin for x in s1.claims] == ["model", "deterministic", "deterministic", "deterministic"]
    assert "s0" not in {u.unit_id for u in c.units}  # nothing to say there
    rejected = compose(lang, described("rejected"), "desc-x")
    assert rejected.description_status == "rejected" and all(x.origin == "deterministic" for u in rejected.units for x in u.claims)
    assert compose(lang, None, "desc-x").description_status == "missing"
    assert compose(lang).description_status is None
    stray = described().model_copy(deep=True)
    stray.output.units[0].unit_id = "nowhere"
    with pytest.raises(LanguageMismatch, match="not units"):
        compose(lang, stray, "desc-x")


# ------------------------------------------------------------------ pipeline and CLI


def test_language_stage_on_a_frozen_run(pipeline, tmp_path):  # noqa: F811
    run = frozen_run(pipeline, sim_bundle(tmp_path / "b"))
    with pytest.raises(InvalidTransition, match="no event language"):
        pipeline.composed(run.id)
    run, layer = pipeline.language(run.id, actor=BY)
    assert run.language_digest == layer.digest() and run.history[-1].kind == "language-built"
    assert run.history[-1].detail["language_digest"] == layer.digest()
    again, same = pipeline.language(run.id)
    assert same == layer and len(again.history) == len(run.history)  # verified, not rebuilt
    run, _ = pipeline.describe(run.id, TEMPLATE, actor=BY)
    set_id = TEMPLATE.set_id(PROMPT_VERSION)
    composed = pipeline.composed(run.id, set_id)
    assert {c.description_status for c in composed.values()} == {"accepted"}
    assert all(c.summary.claims[0].origin == "model" for c in composed.values())
    with pytest.raises(InvalidTransition, match="no description set"):
        pipeline.composed(run.id, "desc-000000000000")
    for claim in (c for e in layer.episodes.values() for c in e.claims()):
        assert not CAUSAL.search(claim.text) and not FUTURE.search(claim.text), claim.text

    path = tmp_path / "runs" / run.id / f"attempt-{run.attempt}" / "language.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    claims = next(e for e in stored["episodes"].values() if e["summary"])["summary"]
    claims[0]["text"] += " It was applied."
    path.write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(LanguageMismatch):
        pipeline.language(run.id)
    with pytest.raises(InvalidTransition, match="does not match the digest"):
        pipeline.composed(run.id)


def test_language_from_an_older_version_is_rebuilt_not_trusted(pipeline, tmp_path):  # noqa: F811
    run = frozen_run(pipeline, sim_bundle(tmp_path / "b"))
    run, layer = pipeline.language(run.id, actor=BY)
    path = tmp_path / "runs" / run.id / f"attempt-{run.attempt}" / "language.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["version"] = "traceforge-event-language/0.0.9"
    path.write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(InvalidTransition, match="run language again"):
        pipeline.composed(run.id)
    run, rebuilt = pipeline.language(run.id, actor=BY)
    assert rebuilt == layer and run.language_digest == layer.digest()
    assert run.history[-1].kind == "language-rebuilt" and run.history[-1].detail["previous_version"] == "traceforge-event-language/0.0.9"
    assert pipeline.composed(run.id)


def test_language_needs_a_frozen_run(pipeline, tmp_path):  # noqa: F811
    run, _, _ = to_report(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    with pytest.raises(InvalidTransition, match="cannot language a run that is reported"):
        pipeline.language(run.id)


def test_cli_language_and_compose(tmp_path, capsys):
    store = RunStore(tmp_path / "runs")
    run = frozen_run(Pipeline(store), make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    runs = ["--runs", str(tmp_path / "runs")]
    assert cli([*runs, "compose", run.id]) == 2
    assert "no event language" in capsys.readouterr().err
    assert cli([*runs, "language", run.id, "--by", BY]) == 0
    out = capsys.readouterr().out
    assert f"event language ({LANGUAGE_VERSION}) for 2 episodes" in out and "event language digest:" in out
    assert cli([*runs, "compose", run.id, "--limit", "1"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("== ") and "[summary]" in out and "Recorded event Phishing (T1566)" in out  # cut episode: public prefix only
    assert cli([*runs, "compose", run.id, "--json", "--limit", "1"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["units"]
