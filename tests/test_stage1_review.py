"""Regression tests for the Stage 1 second review (2026-11-19)."""

import json



from test_agent_tools import _sim
from test_ingest_agent import GOOD, OPTIONS, Scripted, finish, step, wire
from test_plan_reader import TABLE_PLAN, _bundle, _jsonl
from test_plan_run import hand_plan, unknown
from test_run import BY, clock, sim_bundle
from traceforge.ingest.agent import propose
from traceforge.ingest.agent_tools import BundleTools
from traceforge.ingest.plan import ReadingPlan
from traceforge.ingest.plan_reader import execute
from traceforge.run import Action, Gate1Request, Pipeline, RunStore
from traceforge.trace.model import Severity


def _errors(ds):
    return [f for f in ds.findings if f.severity is Severity.ERROR]


def test_steps_with_missing_or_mixed_timestamps_and_odd_indexes_do_not_crash(tmp_path):
    rows = [{"id": "a", "events": [
        {"at": "2026-01-01T10:00:00Z", "kind": "x"},
        {"at": None, "kind": "y"},
        {"at": "2026-01-01T09:00:00", "kind": "z", "n": "inf"},
    ]}]
    b = _bundle(tmp_path, [{"id": "r", "path": "r.jsonl"}], {"r.jsonl": _jsonl(rows)})
    plan = ReadingPlan.model_validate({
        "records": {"table": "r", "id": "id"},
        "episodes": {"time_model": "timestamped"},
        "steps": [{"each": "/events/*", "id": "kind", "timestamp": "at", "index": "n"}],
        "events": [{"each": "/events/*", "type": "kind", "step": "kind"}],
    })
    ep = execute(b, plan).episodes[0]
    assert [s.id for s in ep.steps] == ["y", "z", "x"]  # no time first, then by date-time (naive read as UTC)


def test_a_pattern_mismatch_anywhere_is_an_error(tmp_path):
    files = {"rel.csv": "doc,a,b,rel\nd1,E1: open,E2,NEXT\nd1,E2: run,oops,NEXT\n", "docs/d1.md": "text"}
    b = _bundle(tmp_path, [{"id": "rel", "path": "rel.csv"}], files, documents=[{"path": "docs", "pattern": "*.md"}])
    ds = execute(b, ReadingPlan.model_validate(TABLE_PLAN))
    err = [f for f in _errors(ds) if f.code == "pattern-mismatch"]
    assert len(err) == 1 and "/b of record 'row-1'" in err[0].message  # once per cell, though two rules read it


def test_join_and_variant_columns_take_a_leading_slash_and_ids_may_be_nested(tmp_path):
    files = {"a.jsonl": _jsonl([{"meta": {"sid": "x"}, "k": "x", "v": 1}]), "b.jsonl": _jsonl([{"k": "x", "w": 5}])}
    b = _bundle(tmp_path, [{"id": "a", "path": "a.jsonl"}, {"id": "b", "path": "b.jsonl"}], files)
    plan = ReadingPlan.model_validate({
        "records": {"table": "a", "id": "meta/sid", "join": [{"table": "b", "on": "/k"}]},
        "episodes": {"time_model": "ordinal"},
        "outcomes": [{"name": {"const": "w"}, "value": "w"}],
    })
    ds = execute(b, plan)
    assert not _errors(ds) and [e.id for e in ds.episodes] == ["x"] and ds.episodes[0].outcomes[0].value == 5
    missing = ReadingPlan.model_validate({**plan.model_dump(mode="json"), "records": {"table": "a", "id": "nope"}})
    f = next(f for f in execute(b, missing).findings if f.code == "record-id-unread")
    assert f.severity is Severity.ERROR and "1 of 1 rows" in f.message


def test_relations_take_the_prefix_of_the_events_they_name(tmp_path):
    rows = [{"id": "a", "ev": [{"eid": "1", "t": "x"}, {"eid": "2", "t": "y"}], "rel": [{"s": "1", "o": "2", "l": "NEXT"}]}]
    b = _bundle(tmp_path, [{"id": "r", "path": "r.jsonl"}], {"r.jsonl": _jsonl(rows)})
    plan = ReadingPlan.model_validate({
        "records": {"table": "r", "id": "id"}, "episodes": {"time_model": "ordinal"},
        "events": [{"each": "/ev/*", "id": "eid", "id_prefix": "e/", "type": "t"}],
        "relations": [{"each": "/rel/*", "source": "s", "target": "o", "label": "l", "meaning": {"NEXT": "before"}, "id_prefix": "e/"}],
    })
    from traceforge.trace import validate_dataset

    ds = execute(b, plan)
    r = ds.episodes[0].relations[0]
    assert (r.source_id, r.target_id) == ("e/1", "e/2") and not [f for f in validate_dataset(ds) if f.severity is Severity.ERROR]


def test_the_agent_may_not_set_cite(tmp_path):
    b = _sim(tmp_path)
    tools = {t.name: t for t in BundleTools(b, "shapes").tools()}
    assert "only a person may override it" in tools["try_plan"].run(json.dumps({**GOOD, "cite": "evidence"}))
    sneaky = step("finish", "done", plan={**wire(GOOD), "cite": "evidence"}, final={"summary": "s", "context_use": None})
    p = propose(b, OPTIONS, consent_by="t", client=Scripted([sneaky, finish(GOOD)]), use_context=False)
    assert p.repaired and "only a person may override it" in p.steps[0].observation and p.plan.cite is None


def test_reader_failures_are_shown_not_fatal(tmp_path, monkeypatch):
    b = _sim(tmp_path)

    def broken(*args, **kwargs):
        raise TypeError("can't compare offset-naive and offset-aware datetimes")

    monkeypatch.setattr("traceforge.ingest.agent_tools.execute", broken)
    tools = {t.name: t for t in BundleTools(b, "shapes").tools()}
    assert tools["try_plan"].run(json.dumps(GOOD)).startswith("the plan failed while reading: TypeError")
    p = propose(b, OPTIONS, consent_by="t", client=Scripted([finish(GOOD), finish(GOOD)]), use_context=False)
    assert p.status == "failed" and "rule 2: the plan failed while reading" in p.steps[0].observation


def test_resubmitting_a_bundle_that_names_a_plan_keeps_the_run_consistent(tmp_path):
    pipeline = Pipeline(RunStore(tmp_path / "runs"), clock=clock())
    run = pipeline.start(sim_bundle(tmp_path / "b"))
    assert run.reading_plan is None
    run = pipeline.gate1(run.id, Gate1Request(action=Action.REVISE, decided_by=BY, review_digest=run.review_digest, note="read it by a plan"))
    revised = unknown(sim_bundle(tmp_path / "b2"))
    plan = hand_plan("simphysqa-spq02-pairs")
    (revised / "reading_plan.json").write_text(plan.model_dump_json(), encoding="utf-8")
    m = json.loads((revised / "manifest.json").read_text(encoding="utf-8"))
    (revised / "manifest.json").write_text(json.dumps({**m, "adapter": "plan:reading_plan.json"}), encoding="utf-8")
    run = pipeline.resubmit(run.id, revised, actor=BY)
    assert run.reading_plan == plan
    run = pipeline.gate1(run.id, Gate1Request(action=Action.APPROVE, decided_by=BY, review_digest=run.review_digest))
    assert run.state.value == "mapping_approved"


def test_dry_runs_fit_the_grouping_partition_cost(tmp_path):
    """The profiler's partition is built from the groups, so many distinct keys stay cheap."""
    import time

    from traceforge.ingest.profile import profile_table

    rows = [{"k": f"g{i // 2}", "x": i} for i in range(4000)]
    t = time.perf_counter()
    tp = profile_table("t", rows)
    assert time.perf_counter() - t < 5
    g = next(g for g in tp.groupings if g.path == "/k")
    assert len(g.partition) == 2000
