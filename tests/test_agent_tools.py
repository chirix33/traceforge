"""The profiler's hints and the agent's tools with egress tiers (Stage 1, design D4, D5, D6 rule 6, Q4)."""

import json

import pytest

from test_plan_reader import NESTED_PLAN, _bundle, _jsonl, _runs
from traceforge.ingest.agent_tools import CAPS, BundleTools, fmt_mask
from traceforge.ingest.plan import ReadingPlan
from traceforge.ingest.plan_reader import execute
from traceforge.ingest.profile import merge_suggestion, profile_bundle, uncovered_lists


def _sim(tmp_path, n=3):
    """Records q0..q(n-1): two horizons of rollout r1 (same trace), then other rollouts."""
    rows = _runs(2) + [{**r, "sample_id": f"z{i}", "meta": {"run": f"r{i + 2}", "split": "test"}} for i, r in enumerate(_runs(n))]
    for r in rows:
        r["secret_note"] = "the answer is forty-two, measured carefully"
        r["input"]["answer_spec"] = [{"target": "x"}, {"target": "v"}]
    pairs = "alt,parent,omitted\nz1,z0,push\n"
    files = {"recs.jsonl": _jsonl(rows), "pairs.csv": pairs, "docs/d1.md": "Confidential report text that must not leave."}
    return _bundle(tmp_path, [{"id": "recs", "path": "recs.jsonl"}, {"id": "pairs", "path": "pairs.csv"}], files,
                   documents=[{"path": "docs", "pattern": "*.md"}])


def test_format_masks():
    assert fmt_mask("T1566: Phishing") == "A9999: Aaa+"
    assert fmt_mask("2026-01-03T10:00Z") == "9999-99-99A99:99A"
    assert len(fmt_mask("x" * 500)) <= 43


def test_profile_hints(tmp_path):
    b = _sim(tmp_path)
    prof = profile_bundle(b)
    recs = prof.tables["recs"]
    assert "/sample_id" in recs.id_candidates
    run = next(g for g in recs.groupings if g.path == "/meta/run")
    assert run.same_trace and run.shared_list in ("/input/states", "/reference/states", "/input/answer_spec")
    assert "/input/states/*/timestamp" in recs.time_numeric or "/reference/states/*/timestamp" in recs.time_numeric
    links = {(l.table, l.column, l.target) for l in prof.links}
    assert ("pairs", "alt", "recs") in links and ("pairs", "parent", "recs") in links
    assert "/input/answer_spec" in prof.flagged["recs"] and "/reference/states" in prof.flagged["recs"]


def test_rule6_coverage_and_ignored(tmp_path):
    b = _sim(tmp_path)
    prof = profile_bundle(b)
    plan = ReadingPlan.model_validate(NESTED_PLAN)
    assert set(uncovered_lists(prof, plan)) == {"/input/answer_spec"}
    without_future = ReadingPlan.model_validate({**NESTED_PLAN, "steps": NESTED_PLAN["steps"][:1], "observations": NESTED_PLAN["observations"][:1]})
    assert "/reference/states" in uncovered_lists(prof, without_future)  # the failed SPQ02 run's mistake
    ignoring = ReadingPlan.model_validate({**NESTED_PLAN, "ignored": {"input/answer_spec": "the source's question format"}})
    assert uncovered_lists(prof, ignoring) == {}


def test_merge_suggestion(tmp_path):
    b = _sim(tmp_path)
    prof = profile_bundle(b)
    ungrouped = ReadingPlan.model_validate({**NESTED_PLAN, "episodes": {**NESTED_PLAN["episodes"], "key": None},
                                            "variants": {"table": "pairs", "alternative": "alt", "of": "parent", "omitted": "omitted"}})
    n = len(execute(b, ungrouped).episodes)
    s = merge_suggestion(b, ungrouped, prof, n)
    assert s is not None and s.key == "/meta/run" and s.episodes_now == 5 and s.episodes_after == 4 and s.errors_after == 0
    assert "same trace" in s.evidence and s.plan.episodes.key.path == "/meta/run"
    # the agents usually write the record id as the key: that groups nothing either
    by_id = ReadingPlan.model_validate({**ungrouped.model_dump(mode="json"), "episodes": {**NESTED_PLAN["episodes"], "key": "sample_id"}})
    s2 = merge_suggestion(b, by_id, prof, n)
    assert s2 is not None and s2.key == "/meta/run" and s2.episodes_after == 4
    grouped = ReadingPlan.model_validate(NESTED_PLAN)
    assert merge_suggestion(b, grouped, prof, len(execute(b, grouped).episodes)) is None  # already grouped


def test_shapes_tier_shows_no_values_text_or_documents(tmp_path):
    b = _sim(tmp_path)
    tools = {t.name: t for t in BundleTools(b, "shapes").tools()}
    seen = "\n".join([
        tools["overview"].run(None), tools["structure"].run(None), tools["fields"].run("recs"),
        tools["sample"].run("recs 0"), tools["values"].run("recs /secret_note"), tools["document"].run("d1"),
        tools["values"].run("recs reference/states/*/measurements/*/value"),
        tools["try_plan"].run(json.dumps(NESTED_PLAN)),
    ])
    assert "forty-two" not in seen and "Confidential" not in seen
    assert "1.0" not in tools["values"].run("recs reference/states/*/measurements/*/value")
    assert '"push"' in tools["values"].run("recs input/events/*/type")  # small category sets keep their names
    # the time axis is shown in every tier
    t = tools["time"].run("recs reference/states/*/timestamp")
    assert "Typical gap between successive values: 0.1" in t


def test_time_tool_shows_ranges_only_for_a_time_axis_in_shapes(tmp_path):
    rows = [{"id": f"r{k}", "readings": [{"t_min": 3 * i + k, "value": v} for i, v in enumerate((143.03, 139.71, 165.77, 125.26))]}
            for k in range(2)]
    b = _bundle(tmp_path, [{"id": "recs", "path": "recs.jsonl"}], {"recs.jsonl": _jsonl(rows)})
    shapes = {t.name: t for t in BundleTools(b, "shapes").tools()}
    values = shapes["time"].run("recs /readings/*/value")
    assert not any(v in values for v in ("143.03", "139.71", "165.77", "125.26"))  # measurements: no values, range or gap
    assert "not a time axis" in values and "Typical gap" not in values and "starts between" not in values
    axis = shapes["time"].run("recs /readings/*/t_min")  # a time axis keeps its range and typical gap
    assert "Typical gap between successive values: 3." in axis and "Each list starts between 0 and 1 and ends between 9 and 10." in axis
    samples = {t.name: t for t in BundleTools(b, "samples").tools()}
    assert "125.26" in samples["time"].run("recs /readings/*/value")  # the samples tier is unchanged


def test_samples_tier_shows_cut_examples_and_document_openings(tmp_path):
    b = _sim(tmp_path)
    tools = {t.name: t for t in BundleTools(b, "samples").tools()}
    assert "forty-two" in tools["values"].run("recs /secret_note")
    assert tools["document"].run("d1").endswith("Confidential report text that must not leave.")
    sample = tools["sample"].run("recs 0")
    assert '"\\"' not in sample  # strings are quoted once


def test_tools_cap_count_and_tolerate_paths(tmp_path):
    b = _sim(tmp_path)
    bt = BundleTools(b, "samples")
    tools = {t.name: t for t in bt.tools()}
    assert tools["values"].run("recs meta/run") == tools["values"].run("recs /meta/run")
    assert "no table" in tools["fields"].run("nope")
    assert "could not run" in tools["values"].run("recs")
    assert "not valid" in tools["try_plan"].run('{"records": 1}')
    assert all(c.out_chars <= CAPS.get(c.tool, 2500) + 40 for c in bt.log)
    assert bt.chars_out == sum(c.out_chars for c in bt.log) and len(bt.log) == 5
    with pytest.raises(ValueError, match="unknown tier"):
        BundleTools(b, "everything")


def test_try_plan_reports_coverage_and_keeps_drafts(tmp_path):
    b = _sim(tmp_path)
    bt = BundleTools(b, "shapes")
    tools = {t.name: t for t in bt.tools()}
    out = tools["try_plan"].run(json.dumps(NESTED_PLAN))
    assert out.startswith("Read ") and "NOT COVERED /input/answer_spec" in out
    assert "/secret_note" in out  # what is not read
    broken = {**NESTED_PLAN, "episodes": {**NESTED_PLAN["episodes"], "document": {"const": "none"}}}
    assert "ERROR missing-document" in tools["try_plan"].run(json.dumps(broken))
    assert [e for _, e in bt.drafts] == [0, 4]
