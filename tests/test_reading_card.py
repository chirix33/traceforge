"""The Gate 1 reading card and the Stage 1 CLI (design D9, D12, Q4, Q9)."""

import json

from test_agent_tools import _sim
from test_ingest_agent import GOOD, Scripted, finish, step, wire
from test_plan_reader import NESTED_PLAN, TABLE_PLAN, _bundle, _jsonl, _runs
from traceforge.ingest import ingest
from traceforge.ingest.card import build_card, render_card_html, render_card_text
from traceforge.ingest.per_record import describe, per_record_fields
from traceforge.ingest.plan import ReadingPlan
from traceforge.ingest.plan_reader import execute
from traceforge.run import RunStore
from traceforge.run.__main__ import main as cli


def _cti(tmp_path):
    files = {"rel.csv": "doc,a,b,rel,comment\nd1,E1: open,E2: run,NEXT,\nd1,E2: run,E3: stop,NEXT,ok\nd2,E1: open,E2: run,OVERLAP,\n",
             "docs/d1.md": "text one", "docs/d2.md": "text two"}
    return _bundle(tmp_path, [{"id": "rel", "path": "rel.csv"}], files, documents=[{"path": "docs", "pattern": "*.md"}])


def test_card_puts_the_choices_first_and_shows_real_examples(tmp_path):
    b = _cti(tmp_path)
    events = [TABLE_PLAN["events"][0], {**TABLE_PLAN["events"][1], "label": {"path": "b", "pattern": r"^E\d+: (.*)$"}}]
    plan = ReadingPlan.model_validate({**TABLE_PLAN, "events": events, "entities": [{"id": {"const": "actor"}, "kind": {"const": "actor"}}],
                                       "relations": [{**TABLE_PLAN["relations"][0], "meaning": {"NEXT": "before", "OVERLAP": "overlap"}}],
                                       "ignored": {"comment": "annotator notes"}})
    r = ingest(tmp_path / "b", plan=plan)
    assert r.ok, r.findings
    card = build_card(b, plan, r.dataset, r.findings)
    text = render_card_text(card)
    assert text.index("The big choices") < text.index("What is read") < text.index("Please confirm")
    assert "all records with the same `doc`: 2 episodes from 3 records" in text
    assert "labels written about the documents" in text
    assert "e.g. " in text and "[from rel.csv, line 2, column a]" in text  # the file's own line number
    assert "a constant, set by the plan and not read from the data: entities rule 1: id is \"actor\"" in text
    assert "label meanings: NEXT -> before, OVERLAP -> overlap" in text
    assert "comment: annotator notes" in text
    page = render_card_html(card)
    assert "<script" not in page and "<details" in page and "Reading plan for t" in page


def test_card_offers_the_merge_and_flags_one_record_per_episode(tmp_path):
    b = _sim(tmp_path)
    plan = ReadingPlan.model_validate({**GOOD, "episodes": {**GOOD["episodes"], "key": None},
                                       "variants": {"table": "pairs", "alternative": "alt", "of": "parent", "omitted": "omitted"}})
    r = ingest(tmp_path / "b", plan=plan)
    card = build_card(b, plan, r.dataset, r.findings)
    assert card.merge is not None and card.merge.key == "/meta/run" and card.merge.episodes_after == 4
    assert any("one record per episode" in f for f in card.flags)
    assert "the time unit 's' (not written in the data" in card.confirm[0]


def test_cli_from_proposal_to_an_exported_plan(tmp_path, capsys, monkeypatch):
    _sim(tmp_path)  # writes the bundle to tmp_path / "b"
    ungrouped = {**GOOD, "episodes": {**GOOD["episodes"], "key": None},
                 "variants": {"table": "pairs", "alternative": "alt", "of": "parent", "omitted": "omitted"}}
    client = Scripted([step("try_plan", plan=wire(ungrouped)), finish(ungrouped, summary="One record is one episode.")])
    monkeypatch.setattr("traceforge.ingest.agent.make_reading_client", lambda options: client)
    runs = tmp_path / "runs"
    base = ["--runs", str(runs), "--env-file", str(tmp_path / "none.env")]

    assert cli([*base, "propose-plan", str(tmp_path / "b"), "--provider", "openai", "--blind"]) == 2
    assert "would be sent to the OpenAI API" in capsys.readouterr().err  # consent first
    assert cli([*base, "propose-plan", str(tmp_path / "b"), "--provider", "openai", "--blind", "--consent-by", "me", "--by", "me"]) == 0
    out = capsys.readouterr().out
    assert "agent finished" in out and "Suggestion: group by `/meta/run`: 5 records -> 4 episodes" in out
    run = RunStore(runs).list()[0]
    assert run.reading_plan == ReadingPlan.model_validate(ungrouped)

    assert cli([*base, "show-plan", run.id, "--html", str(tmp_path / "card.html"), "--steps"]) == 0
    out = capsys.readouterr().out
    assert "1. [try_plan]" in out and "One record is one episode." in out and (tmp_path / "card.html").is_file()

    assert cli([*base, "export-plan", run.id, "--out", str(tmp_path / "plan.json")]) == 2  # not approved yet
    capsys.readouterr()
    assert cli([*base, "edit-plan", run.id, "--by", "me", "--accept-merge", "--note", "same rollout"]) == 0
    run = RunStore(runs).load(run.id)
    assert run.reading_plan.episodes.key.path == "/meta/run"
    assert run.history[-1].detail["elements_changed"] == 1
    assert "Plan elements changed at Gate 1 so far: 1" in capsys.readouterr().out

    assert cli([*base, "gate1", run.id, "approve", "--by", "me", "--digest", run.review_digest]) == 0
    assert cli([*base, "export-plan", run.id, "--out", str(tmp_path / "b" / "reading_plan.json")]) == 0
    assert '"adapter": "plan:reading_plan.json"' in capsys.readouterr().out
    m = json.loads((tmp_path / "b" / "manifest.json").read_text(encoding="utf-8"))
    (tmp_path / "b" / "manifest.json").write_text(json.dumps({**m, "adapter": "plan:reading_plan.json"}), encoding="utf-8")
    again = ingest(tmp_path / "b")
    assert again.plan == run.reading_plan and len(again.dataset.episodes) == 4 and again.ok


# ----------------------------------------------------------------------------- fields that belong to each record

ANSWER_RULE = {"each": "/reference/answer/*", "name": "target_id", "value": "value"}


def _answered(tmp_path, answers, runs=("r1", "r1")):
    """Records q0 and q1 (two horizons of one rollout, by default) with an answer list each."""
    rows = _runs()
    for row, value, run in zip(rows, answers, runs):
        row["reference"]["answer"] = [{"target_id": "x_final", "value": value}]
        row["meta"]["run"] = run
    return _bundle(tmp_path, [{"id": "recs", "path": "recs.jsonl"}], {"recs.jsonl": _jsonl(rows)})


def _card(b, plan):
    ds = execute(b, plan)
    return build_card(b, plan, ds, ds.findings)


def test_card_warns_about_a_field_that_differs_between_records_of_one_trace(tmp_path):
    b = _answered(tmp_path, [1.0, 2.0])
    plan = ReadingPlan.model_validate({**NESTED_PLAN, "outcomes": [ANSWER_RULE]})
    card = _card(b, plan)
    assert [(f.kind, f.field, f.differing, f.groups) for f in card.per_record] == [("outcomes", "/reference/answer/*", 1, 1)]
    text = render_card_text(card)
    assert ("WARNING: `/reference/answer/*` (outcomes) differs between records of the same trace in 1 of 1 group. "
            "It likely belongs to each record's question (such as an answer key) rather than to the trace. "
            "Consider moving it to `ignored`.") in text
    page = render_card_html(card)
    assert "<b>Warning:</b> <code>/reference/answer/*</code> (outcomes) differs" in page and "<script" not in page


def test_no_warning_when_the_records_agree(tmp_path):
    """The two records see the rollout to different lengths (steps s0-s1 and s0-s2): the steps
    they share agree, and so does the answer, so nothing is flagged."""
    b = _answered(tmp_path, [1.0, 1.0])
    card = _card(b, ReadingPlan.model_validate({**NESTED_PLAN, "outcomes": [ANSWER_RULE]}))
    assert card.per_record == [] and "WARNING" not in render_card_text(card)


def test_no_warning_for_single_record_traces(tmp_path):
    b = _answered(tmp_path, [1.0, 2.0], runs=("r1", "r2"))
    card = _card(b, ReadingPlan.model_validate({**NESTED_PLAN, "outcomes": [ANSWER_RULE]}))
    assert card.merge is None and card.per_record == []


def test_the_merge_suggestion_grouping_is_checked_when_the_plan_does_not_group(tmp_path):
    b = _answered(tmp_path, [1.0, 2.0])
    grouped = ReadingPlan.model_validate({**NESTED_PLAN, "outcomes": [ANSWER_RULE]})
    alone = grouped.model_copy(update={"episodes": grouped.episodes.model_copy(update={"key": None})})
    assert per_record_fields(b, alone) == []  # no grouping to check
    [f] = per_record_fields(b, alone, merged=grouped)
    assert f.suggested and f.kind == "outcomes"
    assert "of the same trace (grouped by `/meta/run` as suggested) in 1 of 1 group." in describe(f, "/meta/run")


def test_relations_are_a_set_so_records_never_disagree_on_them(tmp_path):
    """Two rows of one document give the same pair different meanings: the reader keeps both
    (a pair may carry several relations), so this is not a field of each record."""
    files = {"rel.csv": "doc,a,b,rel\nd1,E1: open,E2: run,NEXT\nd1,E1: open,E2: run,OVERLAP\n", "docs/d1.md": "text one"}
    b = _bundle(tmp_path, [{"id": "rel", "path": "rel.csv"}], files, documents=[{"path": "docs", "pattern": "*.md"}])
    plan = ReadingPlan.model_validate({**TABLE_PLAN, "relations": [{**TABLE_PLAN["relations"][0], "meaning": {"NEXT": "before", "OVERLAP": "overlap"}}]})
    assert per_record_fields(b, plan) == []
