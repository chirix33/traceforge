import json

import pytest

from test_chronocti_adapter import ROWS, make_bundle as make_cti_bundle
from test_run import BY, clock, sim_bundle
from test_simphysqa_adapter import DRIVING
from traceforge.capability import Family, build_report
from traceforge.ingest import EditError, MappingEdits, ingest
from traceforge.run import (
    Action,
    DataChanged,
    Gate1Decision,
    Gate1Request,
    GateError,
    IngestSummary,
    InvalidTransition,
    MappingEditRequest,
    Pipeline,
    RunState,
    RunStore,
)
from traceforge.run.__main__ import main as cli
from traceforge.trace import EventRole, Severity, TemporalRelation

LATER_ROW = ("r-2", "T1082: System Information Discovery", "T1105: Ingress Tool Transfer", "LATER", None, "eval")
GROUP = DRIVING["metadata"]["base_scenario_id"]
INTERVENTION = "scheduled_intervention"


def codes(findings, severity=None):
    return [f.code for f in findings if severity is None or f.severity is severity]


# ------------------------------------------------------------------ applying edits


def test_edits_must_refer_to_something_in_the_data(tmp_path):
    edits = MappingEdits(
        exclude_episodes={"r-9": "typo"},
        relation_labels={"NEXTT": TemporalRelation.BEFORE},
        event_roles={"T9999": EventRole.CONTROL},
        vocabulary={"T0000": "nothing"},
        time_unit="ms",
    )
    with pytest.raises(EditError) as exc:
        ingest(make_cti_bundle(tmp_path / "b"), edits)
    assert len(exc.value.problems) == 5
    assert "continuous time" in exc.value.problems[-1]


def test_lenient_edits_drop_what_no_longer_applies(tmp_path):
    edits = MappingEdits(exclude_episodes={"r-9": "gone", "r-2": "not needed"}, vocabulary={"T1566": "Phishing email"})
    result = ingest(make_cti_bundle(tmp_path / "b"), edits, strict_edits=False)
    assert codes(result.findings, Severity.WARNING).count("edit-dropped") == 1
    assert result.edits.exclude_episodes == {"r-2": "not needed"}
    assert [e.id for e in result.dataset.episodes] == ["r-1"]
    assert result.dataset.vocabulary["T1566"] == "Phishing email"


def test_cannot_exclude_everything(tmp_path):
    with pytest.raises(EditError, match="every episode"):
        ingest(make_cti_bundle(tmp_path / "b"), MappingEdits(exclude_episodes={"r-1": "", "r-2": ""}))


def test_relabelling_merges_labels_that_now_mean_the_same(tmp_path):
    # r-1 has T1204 -> T1059 as both OVERLAP and NEXT
    plain = ingest(make_cti_bundle(tmp_path / "a")).dataset.episodes[0]
    edited = ingest(make_cti_bundle(tmp_path / "b"), MappingEdits(relation_labels={"overlap": TemporalRelation.BEFORE}))
    ep = edited.dataset.episodes[0]
    assert len(ep.relations) == len(plain.relations) - 1
    assert {r.relation for r in ep.relations} == {TemporalRelation.BEFORE}
    # the adapter already read OVERLAP through the edit; the summary must still say it applied
    message = next(f.message for f in edited.findings if f.code == "edit-relations")
    assert message.endswith("1 relations carry these labels")


def test_unknown_label_blocks_until_given_a_meaning(tmp_path):
    rows = [*ROWS, LATER_ROW]
    blocked = ingest(make_cti_bundle(tmp_path / "a", rows=rows))
    assert not blocked.ok and "unknown-relation" in codes(blocked.findings, Severity.ERROR)
    assert "Gate 1" in next(f.message for f in blocked.findings if f.code == "unknown-relation")
    fixed = ingest(make_cti_bundle(tmp_path / "b", rows=rows), MappingEdits(relation_labels={"Later": TemporalRelation.BEFORE}))
    assert fixed.ok
    r2 = next(e for e in fixed.dataset.episodes if e.id == "r-2")
    assert any(r.label == "LATER" and r.relation is TemporalRelation.BEFORE for r in r2.relations)


def test_excluding_a_base_takes_its_alternative_with_it(tmp_path):
    other = json.loads(json.dumps(DRIVING))
    other["sample_id"], other["metadata"]["base_scenario_id"] = "other", "other-group"
    bundle = sim_bundle(tmp_path / "b")
    with (bundle / "records.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("\n" + json.dumps(other))
    result = ingest(bundle, MappingEdits(exclude_episodes={GROUP: "bad run"}))
    assert result.ok
    assert [e.id for e in result.dataset.episodes] == ["other-group"]
    assert codes(result.findings).count("edit-exclude") == 2


def test_event_roles_change_what_the_checker_sees(tmp_path):
    bundle = sim_bundle(tmp_path / "b")
    before = {v.family: v.status for v in build_report(ingest(bundle).dataset).families}
    assert before[Family.COUNTERFACTUAL] == "supported"
    result = ingest(bundle, MappingEdits(event_roles={INTERVENTION: EventRole.OCCURRENCE}))
    # the declared pair now omits something that is not an intervention: a structural error
    assert "bad-variant-intervention" in codes(result.findings, Severity.ERROR)


def test_time_unit_and_digest(tmp_path):
    result = ingest(sim_bundle(tmp_path / "b"), MappingEdits(time_unit="seconds"))
    assert {e.time_unit for e in result.dataset.episodes} == {"seconds"}
    a = MappingEdits(vocabulary={"x": "1", "y": "2"})
    b = MappingEdits(vocabulary={"y": "2", "x": "1"})
    assert a.digest() == b.digest() != MappingEdits().digest()


# ------------------------------------------------------------------ the edit step in a run


@pytest.fixture
def pipeline(tmp_path):
    return Pipeline(RunStore(tmp_path / "runs"), clock=clock())


def edit(p, run, edits, note=None):
    return p.edit_mapping(run.id, MappingEditRequest(decided_by=BY, note=note, edits=edits, base_mapping_digest=run.mapping_digest))


def test_edit_loop_until_gate1_can_approve(pipeline, tmp_path):
    run = pipeline.start(make_cti_bundle(tmp_path / "b", rows=[*ROWS, LATER_ROW]))
    with pytest.raises(GateError, match="errors must be fixed"):
        pipeline.gate1(run.id, Gate1Request(action=Action.APPROVE, decided_by=BY, review_digest=run.review_digest))

    # an edit that leaves the error in place is kept, so the person can see it
    run = edit(pipeline, run, MappingEdits(vocabulary={"T1566": "Phishing"}), note="readable names")
    summary = pipeline.store.read_artifact(run, "ingest", IngestSummary)
    assert not summary.ok and run.state is RunState.INGESTED

    old_review = run.review_digest
    edits = run.mapping_edits.model_copy(deep=True)
    edits.relation_labels["LATER"] = TemporalRelation.BEFORE
    run = edit(pipeline, run, edits)
    assert pipeline.store.read_artifact(run, "ingest", IngestSummary).ok

    with pytest.raises(GateError, match="changed since they were shown"):
        pipeline.gate1(run.id, Gate1Request(action=Action.APPROVE, decided_by=BY, review_digest=old_review))
    run = pipeline.gate1(run.id, Gate1Request(action=Action.APPROVE, decided_by=BY, review_digest=run.review_digest))
    decision = pipeline.store.read_artifact(run, "gate1", Gate1Decision)
    assert decision.mapping_edits.relation_labels == {"LATER": TemporalRelation.BEFORE}
    assert decision.review_digest == run.review_digest

    # both edit versions are kept for audit, and the report is built from the edited data
    assert pipeline.store.has_artifact(run, "edit-1") and pipeline.store.has_artifact(run, "edit-2")
    edits_in_history = [e for e in run.history if e.kind == "gate1:edit"]
    assert [e.detail["edit"] for e in edits_in_history] == [1, 2]
    assert edits_in_history[1].detail["changes"] == {"relation_labels": 1, "vocabulary": 1}
    run, report, _ = pipeline.build_report(run.id)
    assert report.total_episodes == 2


def test_edit_requests_are_checked_before_anything_changes(pipeline, tmp_path):
    run = pipeline.start(make_cti_bundle(tmp_path / "b"))
    with pytest.raises(GateError, match="no such episode"):
        edit(pipeline, run, MappingEdits(exclude_episodes={"r-404": "typo"}))
    with pytest.raises(GateError, match="already in effect"):
        edit(pipeline, run, MappingEdits())
    later = edit(pipeline, run, MappingEdits(exclude_episodes={"r-2": "duplicate report"}))
    with pytest.raises(GateError, match="edited since you loaded it"):
        edit(pipeline, run, MappingEdits(vocabulary={"T1566": "x"}))  # still based on the old version
    assert pipeline.store.load(run.id).revision == later.revision


def test_edits_only_while_waiting_for_gate1(pipeline, tmp_path):
    run = pipeline.start(make_cti_bundle(tmp_path / "b"))
    run = pipeline.gate1(run.id, Gate1Request(action=Action.APPROVE, decided_by=BY, review_digest=run.review_digest))
    with pytest.raises(InvalidTransition, match="cannot edit"):
        edit(pipeline, run, MappingEdits(vocabulary={"T1566": "x"}))


def test_edit_detects_data_changed_on_disk(pipeline, tmp_path):
    bundle = make_cti_bundle(tmp_path / "b")
    run = pipeline.start(bundle)
    (bundle / "reports" / "r-1.md").write_text("edited", encoding="utf-8")
    with pytest.raises(DataChanged):
        edit(pipeline, run, MappingEdits(vocabulary={"T1566": "x"}))
    assert pipeline.store.load(run.id).state is RunState.NEEDS_REVISION


def test_resubmission_carries_edits_that_still_apply(pipeline, tmp_path):
    run = pipeline.start(make_cti_bundle(tmp_path / "b"))
    run = edit(pipeline, run, MappingEdits(exclude_episodes={"r-2": "noise"}, vocabulary={"T1566": "Phishing"}))
    run = pipeline.gate1(run.id, Gate1Request(action=Action.REVISE, decided_by=BY, review_digest=run.review_digest, note="add r-3"))
    revised_rows = [r for r in ROWS if r[0] != "r-2"] + [("r-3", "T1566: Phishing", "T1204: User Execution", "NEXT", None, "eval")]
    run = pipeline.resubmit(run.id, make_cti_bundle(tmp_path / "b2", rows=revised_rows, docs=("r-1", "r-3")), actor=BY)
    assert run.mapping_edits == MappingEdits(vocabulary={"T1566": "Phishing"})
    summary = pipeline.store.read_artifact(run, "ingest", IngestSummary)
    assert "edit-dropped" in codes(summary.findings, Severity.WARNING)


def test_cli_edit_commands(tmp_path, capsys):
    runs = ["--runs", str(tmp_path / "runs")]
    assert cli([*runs, "new", str(make_cti_bundle(tmp_path / "b", rows=[*ROWS, LATER_ROW]))]) == 0
    store = RunStore(tmp_path / "runs")
    run_id = store.list()[0].id
    capsys.readouterr()

    assert cli([*runs, "edit", run_id, "--by", BY, "--relation", "LATER=sometime"]) == 2
    assert "sometime" in capsys.readouterr().err
    assert cli([*runs, "edit", run_id, "--by", BY, "--relation", "LATER=before", "--exclude", "r-2=noisy", "--vocab", "T1566=Phishing"]) == 0
    assert '"LATER":"before"' in capsys.readouterr().out
    assert cli([*runs, "edit", run_id, "--by", BY, "--unset", "exclude:r-2", "--note", "keep r-2 after all"]) == 0
    run = store.load(run_id)
    assert run.mapping_edits.exclude_episodes == {} and run.mapping_edits.vocabulary == {"T1566": "Phishing"}
    assert cli([*runs, "edit", run_id, "--by", BY, "--unset", "vocab:nope"]) == 2
    assert "no such edit" in capsys.readouterr().err

    assert cli([*runs, "show", run_id]) == 0
    assert "review digest (for gate1)" in capsys.readouterr().out
    assert cli([*runs, "gate1", run_id, "approve", "--by", BY, "--digest", run.review_digest[:12]]) == 0
    assert store.load(run_id).state is RunState.MAPPING_APPROVED
