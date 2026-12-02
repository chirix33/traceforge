"""A reading plan inside a run (Stage 1, design D3): Gate 1 binds to it, edits re-read with it,
resubmission carries it forward, and a bundle can name one in its manifest."""

import json
from pathlib import Path

import pytest

from test_chronocti_adapter import make_bundle as make_cti_bundle
from test_run import BY, approve1, clock, sim_bundle
from traceforge.capability import Family
from traceforge.ingest import IngestError, MappingEdits, ReadingPlan, ingest
from traceforge.run import Action, Gate1Request, Gate2Request, GateError, Pipeline, RunState, RunStore
from traceforge.run.models import IngestSummary, PlanEditRequest

PLANS = Path(__file__).parent / "fixtures" / "plans"


def hand_plan(name: str) -> ReadingPlan:
    return ReadingPlan.model_validate_json((PLANS / f"{name}.json").read_text(encoding="utf-8"))


def unknown(root: Path) -> Path:
    """The same bundle with its adapter removed: an upload TraceForge has never seen."""
    m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    m.pop("adapter", None)
    (root / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    return root


@pytest.fixture
def pipeline(tmp_path):
    return Pipeline(RunStore(tmp_path / "runs"), clock=clock())


def test_unknown_bundle_needs_a_plan(tmp_path):
    with pytest.raises(IngestError, match="no reading plan"):
        ingest(unknown(sim_bundle(tmp_path / "b")))


def test_plan_read_matches_the_adapter_through_gate2(pipeline, tmp_path):
    bundle = sim_bundle(tmp_path / "b")
    adapter_run = approve1(pipeline, pipeline.start(bundle))
    _, adapter_report, _ = pipeline.build_report(adapter_run.id)

    plan = hand_plan("simphysqa-spq02-pairs")
    run = pipeline.start(unknown(sim_bundle(tmp_path / "u")), actor=BY, plan=plan)
    assert run.reading_plan == plan and run.plan_digest == plan.digest()
    summary = pipeline.store.read_artifact(run, "ingest", IngestSummary)
    assert summary.adapter == "reading-plan" and summary.plan_digest == plan.digest() and summary.ok
    assert summary.review_digest == run.review_digest
    assert pipeline.store.read_artifact(run, "plan-1", ReadingPlan) == plan
    assert run.history[0].detail["plan"] == "given"

    run = approve1(pipeline, run)
    run, report, digest = pipeline.build_report(run.id)
    assert {v.family: v.status for v in report.families} == {v.family: v.status for v in adapter_report.families}
    approvals = [{"family": v.family, "acknowledged_weaknesses": [w.id for w in v.requirements if w.kind == "quality" and w.passed < w.evaluated],
                  "acknowledged_caveats": v.status == "supported_with_caveats"}
                 for v in report.families if v.status in ("supported", "supported_with_caveats")]
    run = pipeline.gate2(run.id, Gate2Request(action=Action.APPROVE, decided_by=BY, report_digest=digest, families=approvals))
    assert run.state is RunState.FAMILIES_APPROVED


def test_gate1_binds_to_the_plan(pipeline, tmp_path):
    plan = hand_plan("simphysqa-spq02-pairs")
    run = pipeline.start(unknown(sim_bundle(tmp_path / "u")), plan=plan)
    shown = run.review_digest
    # the same data and edits without the plan would be another reading
    assert shown != run.model_copy(update={"reading_plan": None}).review_digest

    edited = plan.model_copy(update={"episodes": plan.episodes.model_copy(update={"time_unit": "ms"})})
    run = pipeline.edit_plan(run.id, PlanEditRequest(decided_by=BY, plan=edited, base_mapping_digest=run.mapping_digest, note="unit"))
    assert run.reading_plan.episodes.time_unit == "ms" and run.review_digest != shown
    event = run.history[-1]
    assert event.kind == "gate1:plan-edit" and event.detail["version"] == 2 and event.detail["elements_changed"] == 1
    assert pipeline.store.read_artifact(run, "plan-2", ReadingPlan) == edited

    with pytest.raises(GateError, match="changed since"):
        pipeline.gate1(run.id, Gate1Request(action=Action.APPROVE, decided_by=BY, review_digest=shown))
    with pytest.raises(GateError, match="edited since"):  # a stale base digest
        pipeline.edit_plan(run.id, PlanEditRequest(decided_by=BY, plan=plan, base_mapping_digest=shown))
    with pytest.raises(GateError, match="already in effect"):
        pipeline.edit_plan(run.id, PlanEditRequest(decided_by=BY, plan=edited, base_mapping_digest=run.mapping_digest))
    run = approve1(pipeline, run)
    assert run.state is RunState.MAPPING_APPROVED


def test_plan_edits_that_break_the_reading(pipeline, tmp_path):
    plan = hand_plan("simphysqa-spq02-pairs")
    run = pipeline.start(unknown(sim_bundle(tmp_path / "u")), plan=plan)
    gone = plan.model_copy(update={"records": plan.records.model_copy(update={"table": "nope"})})
    with pytest.raises(GateError, match="cannot be executed"):
        pipeline.edit_plan(run.id, PlanEditRequest(decided_by=BY, plan=gone, base_mapping_digest=run.mapping_digest))
    assert pipeline.store.load(run.id).state is RunState.INGESTED  # refused, not sent back

    # a plan that reads with errors is kept, but blocks approval
    wire = plan.model_dump(mode="json")
    wire["episodes"]["document"] = {"const": "no-such-document"}
    broken = ReadingPlan.model_validate(wire)
    run = pipeline.edit_plan(run.id, PlanEditRequest(decided_by=BY, plan=broken, base_mapping_digest=run.mapping_digest))
    summary = pipeline.store.read_artifact(run, "ingest", IngestSummary)
    assert not summary.ok and any(f.code == "missing-document" for f in summary.findings)
    with pytest.raises(GateError, match="errors must be fixed"):
        approve1(pipeline, run)


def test_mapping_edits_still_apply_on_top_of_a_plan(pipeline, tmp_path):
    plan = hand_plan("chronocti-eval")
    run = pipeline.start(unknown(make_cti_bundle(tmp_path / "c")), plan=plan)
    summary = pipeline.store.read_artifact(run, "ingest", IngestSummary)
    assert summary.ok  # the mini bundle's labels are all in the plan
    wire = plan.model_dump(mode="json")
    wire["relations"][0]["meaning"] = {"NEXT": "before"}  # forget OVERLAP / CONCURRENT
    narrower = ReadingPlan.model_validate(wire)
    run = pipeline.edit_plan(run.id, PlanEditRequest(decided_by=BY, plan=narrower, base_mapping_digest=run.mapping_digest))
    summary = pipeline.store.read_artifact(run, "ingest", IngestSummary)
    assert {f.code for f in summary.findings if f.severity == "error"} == {"unknown-relation"}
    # a Gate 1 label edit reaches the reader, as it does an adapter
    from traceforge.run.models import MappingEditRequest

    edits = MappingEdits(relation_labels={"OVERLAP": "overlap", "CONCURRENT": "concurrent"})
    run = pipeline.edit_mapping(run.id, MappingEditRequest(decided_by=BY, edits=edits, base_mapping_digest=run.mapping_digest))
    assert pipeline.store.read_artifact(run, "ingest", IngestSummary).ok
    assert run.reading_plan == narrower  # the plan itself is unchanged


def test_resubmission_and_reopening_carry_the_plan(pipeline, tmp_path):
    plan = hand_plan("simphysqa-spq02-pairs")
    edited = ReadingPlan.model_validate({**plan.model_dump(mode="json"), "ignored": {"/input/question": "the source's own question"}})
    run = pipeline.start(unknown(sim_bundle(tmp_path / "u")), plan=plan)
    run = pipeline.edit_plan(run.id, PlanEditRequest(decided_by=BY, plan=edited, base_mapping_digest=run.mapping_digest))
    run = pipeline.gate1(run.id, Gate1Request(action=Action.REVISE, decided_by=BY, review_digest=run.review_digest, note="fix a row"))
    revised = unknown(sim_bundle(tmp_path / "u2"))
    path = revised / "records.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    run = pipeline.resubmit(run.id, revised, actor=BY)
    assert run.attempt == 2 and run.reading_plan == edited  # the latest version, not the first
    assert pipeline.store.read_artifact(run, "plan-1", ReadingPlan) == edited
    run = pipeline.gate1(run.id, Gate1Request(action=Action.REVISE, decided_by=BY, review_digest=run.review_digest, note="again"))
    run = pipeline.reopen(run.id, actor=BY)
    assert run.attempt == 3 and run.reading_plan == edited
    run = approve1(pipeline, run)
    _, report, _ = pipeline.build_report(run.id)
    assert {v.family: v.status for v in report.families}[Family.COUNTERFACTUAL] == "supported"


def test_a_bundle_can_name_an_approved_plan(pipeline, tmp_path):
    root = unknown(sim_bundle(tmp_path / "u"))
    plan = hand_plan("simphysqa-spq02-pairs")
    (root / "reading_plan.json").write_text(plan.model_dump_json(), encoding="utf-8")
    without = ingest(root, plan=plan).dataset.source_digest
    m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    (root / "manifest.json").write_text(json.dumps({**m, "adapter": "plan:reading_plan.json"}), encoding="utf-8")
    result = ingest(root)
    assert result.plan == plan and result.ok and result.dataset.adapter == "reading-plan"
    assert result.dataset.source_digest != without  # the plan file is part of the data digest
    run = pipeline.start(root)
    assert run.reading_plan == plan and run.history[0].detail["plan"] == "bundled"

    (root / "reading_plan.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(IngestError, match="not valid"):
        ingest(root)
    (root / "reading_plan.json").unlink()
    with pytest.raises(IngestError, match="not in the bundle"):
        ingest(root)


def test_adapter_runs_have_no_plan_to_edit(pipeline, tmp_path):
    run = pipeline.start(sim_bundle(tmp_path / "b"))
    assert run.reading_plan is None and run.mapping_digest == run.mapping_edits.digest()
    with pytest.raises(GateError, match="registry adapter"):
        pipeline.edit_plan(run.id, PlanEditRequest(decided_by=BY, plan=hand_plan("simphysqa-spq02-pairs"), base_mapping_digest=run.mapping_digest))
