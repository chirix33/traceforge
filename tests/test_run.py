import itertools
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from test_chronocti_adapter import ROWS, make_bundle as make_cti_bundle
from test_simphysqa_adapter import DRIVING, alternative_of
from traceforge.capability import CapabilityReport, Family
from traceforge.run import (
    Action,
    ConcurrentUpdate,
    DataChanged,
    FamilyApproval,
    Gate1Request,
    Gate2Decision,
    Gate2Request,
    GateError,
    InvalidTransition,
    Pipeline,
    RunNotFound,
    RunState,
    RunStore,
)
from traceforge.run.__main__ import main as cli

BY = "reviewer"
# ROWS label T1204 -> T1059 both NEXT and OVERLAP, which leaves no single time order;
# without the NEXT row, predictive is available (with caveats) for the gate tests.
CONSISTENT_ROWS = [r for r in ROWS if not (r[1].startswith("T1204") and (r[2] or "").startswith("T1059") and r[3] == "NEXT")]


def clock():
    start = datetime(2026, 11, 2, tzinfo=UTC)
    ticks = itertools.count()
    return lambda: start + timedelta(seconds=next(ticks))


@pytest.fixture
def pipeline(tmp_path):
    return Pipeline(RunStore(tmp_path / "runs"), clock=clock())


def sim_bundle(root: Path, with_pair=True) -> Path:
    """The real driving record plus a matched alternative."""
    root.mkdir()
    alt = alternative_of(DRIVING)
    records = [DRIVING, alt] if with_pair else [DRIVING]
    (root / "records.jsonl").write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    tables = [{"id": "records", "path": "records.jsonl"}]
    if with_pair:
        pair = {
            "alternative_sample_id": alt["sample_id"],
            "parent_sample_id": DRIVING["sample_id"],
            "omitted_event_id": DRIVING["input"]["known_events"][0]["event_id"],
        }
        (root / "pairs.json").write_text(json.dumps([pair]), encoding="utf-8")
        tables.append({"id": "pairs", "path": "pairs.json"})
    manifest = {"manifest_version": "1", "dataset_id": "sim", "domain": "physics_simulation", "adapter": "simphysqa", "tables": tables}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def approve1(p, run):
    return p.gate1(run.id, Gate1Request(action=Action.APPROVE, decided_by=BY, review_digest=run.review_digest))


def to_report(p, bundle):
    run = approve1(p, p.start(bundle))
    return p.build_report(run.id)


# ------------------------------------------------------------------ the happy path


def test_full_path_to_families_approved(pipeline, tmp_path):
    run, report, digest = to_report(pipeline, sim_bundle(tmp_path / "b"))
    assert run.state is RunState.REPORTED and run.report_digest == digest
    request = Gate2Request(
        action=Action.APPROVE,
        decided_by=BY,
        report_digest=digest,
        families=[FamilyApproval(family=Family.COUNTERFACTUAL), FamilyApproval(family=Family.DIRECT)],
    )
    run = pipeline.gate2(run.id, request)
    assert run.state is RunState.FAMILIES_APPROVED
    decision = pipeline.store.read_artifact(run, "gate2", Gate2Decision)
    assert [a.family for a in decision.approved] == [Family.COUNTERFACTUAL, Family.DIRECT]
    assert decision.approved[0].eligible_episode_ids == [DRIVING["metadata"]["base_scenario_id"]]
    assert set(decision.declined) == {Family.PREDICTIVE, Family.EXPLANATION, Family.CLARIFICATION}
    assert decision.unavailable == []
    assert decision.source_digest == run.source_digest and decision.report_digest == digest
    kinds = [e.kind for e in run.history]
    assert kinds == ["ingested", "gate1:approve", "report-built", "gate2:approve"]
    assert run.history[-1].detail["approved"] == ["counterfactual", "direct"]


# ------------------------------------------------------------------ ordering


def test_steps_cannot_be_skipped_or_repeated(pipeline, tmp_path):
    run = pipeline.start(sim_bundle(tmp_path / "b"))
    with pytest.raises(InvalidTransition, match="next allowed: edit, gate1, cancel"):
        pipeline.build_report(run.id)
    with pytest.raises(InvalidTransition):
        pipeline.gate2(run.id, Gate2Request(action=Action.CANCEL, decided_by=BY, report_digest="x"))
    approve1(pipeline, run)
    with pytest.raises(InvalidTransition):
        approve1(pipeline, run)


def test_cancelled_run_is_final(pipeline, tmp_path):
    run = pipeline.start(sim_bundle(tmp_path / "b"))
    run = pipeline.cancel(run.id, actor=BY, note="wrong file")
    assert run.state is RunState.CANCELLED
    with pytest.raises(InvalidTransition, match="the run is finished"):
        pipeline.cancel(run.id, actor=BY)
    with pytest.raises(InvalidTransition):
        pipeline.resubmit(run.id, tmp_path / "b", actor=BY)


# ------------------------------------------------------------------ Gate 1


def test_gate1_refuses_stale_digest_errors_and_bare_revisions(pipeline, tmp_path):
    bad = pipeline.start(make_cti_bundle(tmp_path / "cti", docs=("r-1",)))  # r-2 text missing
    with pytest.raises(GateError) as exc:
        pipeline.gate1(bad.id, Gate1Request(action=Action.APPROVE, decided_by=BY, review_digest="0" * 64))
    assert len(exc.value.problems) == 2
    assert "changed since they were shown" in exc.value.problems[0] and "errors must be fixed" in exc.value.problems[1]
    with pytest.raises(GateError, match="needs a note"):
        pipeline.gate1(bad.id, Gate1Request(action=Action.REVISE, decided_by=BY, review_digest=bad.review_digest, note="  "))
    run = pipeline.gate1(bad.id, Gate1Request(action=Action.REVISE, decided_by=BY, review_digest=bad.review_digest, note="add r-2"))
    assert run.state is RunState.NEEDS_REVISION
    assert pipeline.store.load(bad.id).revision == run.revision  # nothing else was saved by refused requests


def test_decider_must_be_named(pipeline, tmp_path):
    with pytest.raises(ValueError, match="who is deciding"):
        Gate1Request(action=Action.APPROVE, decided_by="  ", review_digest="x")


# ------------------------------------------------------------------ data integrity


def test_data_edited_after_gate1_sends_run_back(pipeline, tmp_path):
    bundle = sim_bundle(tmp_path / "b")
    run = approve1(pipeline, pipeline.start(bundle))
    pairs = bundle / "pairs.json"
    pairs.write_text(pairs.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(DataChanged, match="changed on disk"):
        pipeline.build_report(run.id)
    run = pipeline.store.load(run.id)
    assert run.state is RunState.NEEDS_REVISION and run.history[-1].kind == "data-changed"


def test_tampered_report_is_refused(pipeline, tmp_path):
    run, report, digest = to_report(pipeline, sim_bundle(tmp_path / "b"))
    path = pipeline.store.root / run.id / "attempt-1" / "report.json"
    tampered = report.model_copy(update={"families": report.families[:1]})
    path.write_text(tampered.model_dump_json(), encoding="utf-8")
    with pytest.raises(DataChanged, match="does not match"):
        pipeline.gate2(run.id, Gate2Request(action=Action.CANCEL, decided_by=BY, report_digest=digest))


# ------------------------------------------------------------------ Gate 2 rules


@pytest.fixture
def cti_run(pipeline, tmp_path):
    run, report, digest = to_report(pipeline, make_cti_bundle(tmp_path / "cti", rows=CONSISTENT_ROWS))
    return run, {v.family: v for v in report.families}, digest


def test_gate2_reports_every_problem_at_once(pipeline, cti_run):
    run, verdicts, digest = cti_run
    assert verdicts[Family.COUNTERFACTUAL].status == "not_supported"
    assert verdicts[Family.DIRECT].status == "supported_with_caveats"
    request = Gate2Request(
        action=Action.APPROVE,
        decided_by=BY,
        report_digest="stale",
        families=[
            FamilyApproval(family=Family.COUNTERFACTUAL),
            FamilyApproval(family=Family.DIRECT),
            FamilyApproval(family=Family.PREDICTIVE, acknowledged_weaknesses=["made-up"]),
            FamilyApproval(family=Family.DIRECT),
        ],
    )
    with pytest.raises(GateError) as exc:
        pipeline.gate2(run.id, request)
    text = "\n".join(exc.value.problems)
    assert "report changed" in text
    assert "counterfactual is not supported" in text
    assert "direct: acknowledge these weaknesses to approve it: answers-bound-to-source" in text
    assert "predictive: made-up are not weaknesses" in text
    assert "predictive: acknowledge its caveats" in text
    assert "direct is listed twice" in text
    assert pipeline.store.load(run.id).state is RunState.REPORTED


def test_gate2_accepts_caveated_families_once_acknowledged(pipeline, cti_run):
    run, verdicts, digest = cti_run
    pred_weak = [r.id for r in verdicts[Family.PREDICTIVE].requirements if r.kind == "quality" and r.passed < r.evaluated]
    request = Gate2Request(
        action=Action.APPROVE,
        decided_by=BY,
        report_digest=digest,
        families=[
            FamilyApproval(family=Family.DIRECT, acknowledged_weaknesses=["answers-bound-to-source"]),
            FamilyApproval(family=Family.PREDICTIVE, acknowledged_weaknesses=pred_weak, acknowledged_caveats=True),
        ],
    )
    run = pipeline.gate2(run.id, request)
    decision = pipeline.store.read_artifact(run, "gate2", Gate2Decision)
    pred = next(a for a in decision.approved if a.family is Family.PREDICTIVE)
    assert pred.status == "supported_with_caveats"
    assert {w.id for w in pred.weaknesses} == set(pred_weak)
    assert any("partial order" in c for c in pred.caveats)
    assert Family.COUNTERFACTUAL in decision.unavailable


def test_gate2_rejects_empty_approval_and_misplaced_families(pipeline, cti_run):
    run, _, digest = cti_run
    with pytest.raises(GateError, match="approve at least one"):
        pipeline.gate2(run.id, Gate2Request(action=Action.APPROVE, decided_by=BY, report_digest=digest))
    with pytest.raises(GateError, match="only be given with approve"):
        pipeline.gate2(
            run.id,
            Gate2Request(action=Action.CANCEL, decided_by=BY, report_digest=digest, families=[FamilyApproval(family=Family.DIRECT)]),
        )
    with pytest.raises(GateError, match="no caveats to acknowledge"):
        pipeline.gate2(
            run.id,
            Gate2Request(
                action=Action.APPROVE,
                decided_by=BY,
                report_digest=digest,
                families=[FamilyApproval(family=Family.DIRECT, acknowledged_weaknesses=["answers-bound-to-source"], acknowledged_caveats=True)],
            ),
        )


# ------------------------------------------------------------------ revision loop


def test_revision_loop_keeps_earlier_attempts(pipeline, tmp_path):
    bundle = sim_bundle(tmp_path / "b", with_pair=False)
    run, report, digest = to_report(pipeline, bundle)
    assert {v.family: v.status for v in report.families}[Family.COUNTERFACTUAL] == "not_supported"
    run = pipeline.gate2(run.id, Gate2Request(action=Action.REVISE, decided_by=BY, report_digest=digest, note="add the matched alternative"))
    assert run.state is RunState.NEEDS_REVISION

    with pytest.raises(GateError, match="identical"):
        pipeline.resubmit(run.id, bundle, actor=BY)

    revised = sim_bundle(tmp_path / "b2", with_pair=True)
    run = pipeline.resubmit(run.id, revised, actor=BY)
    assert (run.state, run.attempt, run.report_digest) == (RunState.INGESTED, 2, None)
    run = approve1(pipeline, run)
    run, report2, _ = pipeline.build_report(run.id)
    assert {v.family: v.status for v in report2.families}[Family.COUNTERFACTUAL] == "supported"
    # the first attempt's report and decision are still on disk
    first = pipeline.store.read_artifact(run, "report", CapabilityReport, attempt=1)
    assert first == report
    assert pipeline.store.read_artifact(run, "gate2", Gate2Decision, attempt=1).action is Action.REVISE


# ------------------------------------------------------------------ storage


def test_concurrent_decisions_cannot_both_win(pipeline, tmp_path):
    run = pipeline.start(sim_bundle(tmp_path / "b"))
    stale_copy = pipeline.store.load(run.id)
    approve1(pipeline, run)
    with pytest.raises(ConcurrentUpdate):
        pipeline.store.commit(stale_copy.model_copy(update={"state": RunState.CANCELLED}))
    assert pipeline.store.load(run.id).state is RunState.MAPPING_APPROVED


def test_run_ids_cannot_escape_the_store(pipeline):
    for bad in ("../x", "a/b", "", "..", "x" * 80):
        with pytest.raises(RunNotFound):
            pipeline.store.load(bad)


def test_unreadable_bundle_creates_no_run(pipeline, tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(Exception, match="manifest"):
        pipeline.start(tmp_path / "empty")
    assert pipeline.store.list() == []


# ------------------------------------------------------------------ command line


def test_cli_walkthrough(tmp_path, capsys):
    runs = ["--runs", str(tmp_path / "runs")]
    bundle = sim_bundle(tmp_path / "b")
    assert cli([*runs, "new", str(bundle)]) == 0
    run = RunStore(tmp_path / "runs").list()[0]

    assert cli([*runs, "gate1", run.id, "approve", "--by", BY, "--digest", run.review_digest[:6]]) == 2
    assert "too short" in capsys.readouterr().err
    assert cli([*runs, "gate1", run.id, "approve", "--by", BY, "--digest", "f" * 64]) == 2
    assert "does not match the one on record" in capsys.readouterr().err
    assert RunStore(tmp_path / "runs").load(run.id).state is RunState.INGESTED
    assert cli([*runs, "gate1", run.id, "approve", "--by", BY, "--digest", run.review_digest[:12]]) == 0
    assert cli([*runs, "report", run.id]) == 0
    out = capsys.readouterr().out
    assert "[YES ] counterfactual" in out and "report digest:" in out

    digest = RunStore(tmp_path / "runs").load(run.id).report_digest
    args = [*runs, "gate2", run.id, "approve", "--by", BY, "--report-digest", digest[:16], "--family", "direct", "--family", "counterfactual"]
    assert cli([*args, "--acknowledge-all"]) == 0
    assert "families_approved" in capsys.readouterr().out
    assert cli([*runs, "show", run.id]) == 0
    out = capsys.readouterr().out
    assert "gate2:approve by reviewer" in out and "next: freeze, cancel" in out


def test_store_retries_when_windows_holds_a_file(pipeline, tmp_path, monkeypatch):
    import os

    import traceforge.run.store as store_module

    run = pipeline.start(sim_bundle(tmp_path / "b"))
    real_replace, real_open = os.replace, os.open
    failures = {"replace": 2, "open": 2}

    def flaky_replace(src, dst):
        if failures["replace"]:
            failures["replace"] -= 1
            raise PermissionError("file in use")
        return real_replace(src, dst)

    def flaky_open(path, flags, *args):
        if str(path).endswith(".lock") and failures["open"]:
            failures["open"] -= 1
            raise PermissionError("delete pending")
        return real_open(path, flags, *args)

    monkeypatch.setattr(store_module.os, "replace", flaky_replace)
    monkeypatch.setattr(store_module.os, "open", flaky_open)
    run = approve1(pipeline, run)
    assert run.state is RunState.MAPPING_APPROVED and failures == {"replace": 0, "open": 0}
