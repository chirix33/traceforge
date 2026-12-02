import json

import openpyxl
import pytest

from test_chronocti_adapter import make_bundle as make_cti_bundle
from test_describe import Scripted, pipeline  # noqa: F401  (fixture)
from test_items import write_pair_bundle
from test_review import ok, submit, with_items
from test_run import BY, CONSISTENT_ROWS
from traceforge.agent import Tool, run_agent
from traceforge.capability import Family
from traceforge.describe import LLMError, LLMResponse
from traceforge.package import verify_package
from traceforge.review import ExampleOptions, ReviewOptions, Route, choose_item, render_packet_html, write_packet
from traceforge.review.example import to_view
from traceforge.run import ConsentRequired, GateError
from traceforge.run.__main__ import main as cli

LOCAL = ExampleOptions(provider="local", model="scripted-1")
CRITERIA = ("reference_answer", "language_fidelity", "qa_validity", "evidence_sufficiency", "public_private_separation")  # as the form names them


def step(tool, argument=None, reason=None):
    return json.dumps({"reason": reason or f"I will use {tool}.", "tool": tool, "argument": argument, "final": None})


def final(quote, judgment="acceptable", **over):
    bad = judgment == "material_error"
    answer = {
        "approach": "This is a direct question, so the rubric asks me to check the value against the source.",
        "criteria": [
            {"criterion": c, "finding": "material_error" if bad and c == "reference_answer" else "acceptable", "why": f"{c} checked", "quotes": [quote]}
            for c in CRITERIA
        ],
        "judgment": judgment,
        "categories": ["reference_error"] if bad else [],
        "note": "The source says otherwise." if bad else "",
        "filling_the_form": [
            {"field": "judgment", "value": judgment, "why": "the finding above"},
            {"field": "criteria columns", "value": "as above", "why": "they are optional, and I checked them"},
            {"field": "category columns", "value": "reference_error" if bad else "", "why": "only a material error names one"},
            {"field": "note", "value": "The source says otherwise." if bad else "", "why": "only a material error needs one"},
        ],
    }
    return json.dumps({"reason": "I have checked everything the rubric asks.", "tool": "finish", "argument": None, "final": {**answer, **over}})


def script(item, last=None):
    """A full run: the reads the rubric calls for, then the answer quoting the question."""
    fact = str(item.private.answer_facts[0])
    return [step("read_question"), step("read_rubric"), step("read_evidence", fact), step("read_annotation"), step("read_cut"), last or final(item.public.question[:25])]


def items_run(p, root):
    run, sid, items = with_items(p, make_cti_bundle(root, rows=CONSISTENT_ROWS))
    return run, sid, items, choose_item(items, items.digest())


# ------------------------------------------------------------------ the loop


def test_the_loop_records_steps_and_gets_one_retry_for_an_unreadable_reply():
    tools = [Tool("look", "look at it", lambda arg: f"saw {arg}")]
    client = Scripted(step("look", "x"), "not json", step("look", "y"), json.dumps({"reason": "done", "tool": "finish", "argument": None, "final": {"a": 1}}))
    run = run_agent(client, "Do it.", "the task", tools, {"type": "object"}, lambda answer, steps: [])
    assert run.status == "finished" and run.final == {"a": 1} and len(run.attempts) == 4
    assert [(s.tool, s.argument, s.observation) for s in run.steps] == [("look", "x", "saw x"), ("look", "y", "saw y"), ("finish", None, None)]
    assert "could not be used: it is not JSON" in client.requests[2].system
    assert "saw x" in client.requests[1].user and "the task" in client.requests[0].user

    twice = run_agent(Scripted("no", "no"), "Do it.", "t", tools, {"type": "object"}, lambda a, s: [])
    assert twice.status == "failed" and twice.finding == "it is not JSON"
    declined = run_agent(Scripted(LLMResponse(None, "m", "refusal")), "Do it.", "t", tools, {"type": "object"}, lambda a, s: [])
    assert declined.status == "failed" and "declined" in declined.finding
    empty = LLMResponse(None, "m", "no-single-output-text")  # not a refusal, so it gets its one retry
    retried = run_agent(Scripted(empty, step("look", "z"), json.dumps({"reason": "done", "tool": "finish", "argument": None, "final": {}})), "Do it.", "t", tools, {"type": "object"}, lambda a, s: [])
    assert retried.status == "finished" and "gave no usable output" in retried.attempts[0].finding
    assert run_agent(Scripted(empty, empty), "Do it.", "t", tools, {"type": "object"}, lambda a, s: []).status == "failed"
    unknown = run_agent(Scripted(step("rm"), step("rm")), "Do it.", "t", tools, {"type": "object"}, lambda a, s: [])
    assert unknown.status == "failed" and "not a tool" in unknown.finding


def test_the_loop_stops_at_its_step_limit_and_cuts_long_results():
    tools = [Tool("look", "look", lambda arg: "x" * 9000)]
    run = run_agent(Scripted(*[step("look")] * 3), "Do it.", "t", tools, {"type": "object"}, lambda a, s: [], max_steps=2)
    assert run.status == "failed" and "2 tool steps ran out" in run.finding and len(run.steps) == 2
    assert run.steps[0].observation.endswith("...(cut here)") and len(run.steps[0].observation) < 8100


def test_provider_failures_are_not_swallowed():
    with pytest.raises(LLMError):
        run_agent(Scripted(LLMError("down", True)), "Do it.", "t", [], {"type": "object"}, lambda a, s: [])


# ------------------------------------------------------------------ the worked example


def test_an_example_is_recorded_with_what_each_tool_showed(pipeline, tmp_path):
    run, sid, items, item = items_run(pipeline, tmp_path / "b")
    assert item.family is Family.DIRECT and choose_item(items, items.digest()) == item  # drawn by the items' digest, so stable
    client = Scripted(*script(item))
    run, example_id, example = pipeline.worked_example(run.id, sid, LOCAL, actor=BY, client=client)
    assert example.status == "finished" and example.item_id == item.item_id and example.final["judgment"] == "acceptable"
    assert run.worked_examples[example_id].judgment == "acceptable" and run.history[-1].kind == "worked-example"
    assert run.state.value == "frozen" or run.state.value == "described"  # it moves nothing
    seen = {s.tool: s.observation for s in example.steps}
    assert item.public.question in seen["read_question"] and item.private.answer_text in seen["read_question"]
    assert "material_error" in seen["read_rubric"] and "Check the value against the source" in seen["read_rubric"]
    assert "criteria is optional" in seen["read_rubric"]  # the form's own rules, so it can say which fields are optional
    assert '"reference_answer"' in seen["read_rubric"] and '"reference":' not in seen["read_rubric"]  # the form's names
    assert {c.criterion for c in to_view(example).criteria} >= {"reference"}  # the record keeps the rubric's own name
    assert "rel.xlsx, sheet Sheet" in seen["read_evidence"]  # the agent is told the real file too
    assert pipeline.worked_examples(run.id)[example_id] == example


def test_the_checker_refuses_invented_quotes_and_rubric_breaks(pipeline, tmp_path):
    run, sid, items, item = items_run(pipeline, tmp_path / "b")
    invented = final("this sentence was never opened")
    good = final(item.public.question[:25])
    client = Scripted(*script(item, invented), good)
    run, _, example = pipeline.worked_example(run.id, sid, LOCAL, actor=BY, client=client)
    assert example.status == "finished" and example.repaired
    (refused,) = [s for s in example.steps if s.tool == "finish" and s.observation]
    assert "is not in what the tools returned" in refused.observation
    assert "is not in what the tools returned" in client.requests[-1].user  # the repair names what was wrong

    # no second repair
    run, _, failed = pipeline.worked_example(run.id, sid, LOCAL, actor=BY, rerun_reason="test", client=Scripted(*script(item, invented), invented))
    assert failed.status == "failed" and "after its one repair" in failed.finding and failed.final is None


def test_a_failed_run_needs_no_reason_to_try_again(pipeline, tmp_path):
    run, sid, items, item = items_run(pipeline, tmp_path / "b")
    bad = final("never opened")
    run, first, _ = pipeline.worked_example(run.id, sid, LOCAL, actor=BY, client=Scripted(*script(item, bad), bad))
    run, second, example = pipeline.worked_example(run.id, sid, LOCAL, actor=BY, client=Scripted(*script(item)))
    assert example.status == "finished" and example.number == 2 and example.rerun_reason is None and set(run.worked_examples) == {first, second}


@pytest.mark.parametrize(
    ("over", "problem"),
    [
        ({"judgment": "material_error"}, "exactly when some criterion"),
        ({"categories": ["reference_error"]}, "acceptable item has no categories"),
        ({"categories": ["made_up"]}, "categories must be from"),
        ({"approach": " "}, "approach is empty"),
        ({"filling_the_form": []}, "filling_the_form lacks"),
        ({"criteria": []}, "criteria lacks"),
    ],
)
def test_the_answer_must_follow_the_rubric(pipeline, tmp_path, over, problem):
    run, sid, items, item = items_run(pipeline, tmp_path / "b")
    reply = json.loads(final(item.public.question[:25]))
    reply["final"].update(over)
    bad = json.dumps(reply)
    run, _, example = pipeline.worked_example(run.id, sid, LOCAL, actor=BY, client=Scripted(*script(item, bad), bad))
    assert example.status == "failed" and problem in example.finding


def test_a_material_error_needs_a_category_and_a_note_and_skipping_the_reads_is_refused(pipeline, tmp_path):
    run, sid, items, item = items_run(pipeline, tmp_path / "b")
    quote = item.public.question[:25]
    no_note = final(quote, "material_error", note="", categories=[])
    run, _, example = pipeline.worked_example(run.id, sid, LOCAL, actor=BY, client=Scripted(*script(item, no_note), no_note))
    assert "needs at least one category and a note" in example.finding
    run, _, shown = pipeline.worked_example(run.id, sid, LOCAL, actor=BY, rerun_reason="test", client=Scripted(*script(item, final(quote, "material_error"))))
    assert shown.status == "finished" and shown.final["categories"] == ["reference_error"]  # a material error is shown as it is
    lazy = final(quote)
    run, _, skipped = pipeline.worked_example(run.id, sid, LOCAL, actor=BY, rerun_reason="test", client=Scripted(step("read_question"), lazy, lazy))
    for tool in ("read_rubric", "read_evidence", "read_annotation", "read_cut"):
        assert tool in skipped.finding


def test_a_rerun_needs_a_reason_and_every_run_stays_on_record(pipeline, tmp_path):
    run, sid, items, item = items_run(pipeline, tmp_path / "b")
    with pytest.raises(GateError, match="nothing to rerun"):
        pipeline.worked_example(run.id, sid, LOCAL, rerun_reason="why not", client=Scripted())
    run, first, _ = pipeline.worked_example(run.id, sid, LOCAL, actor=BY, client=Scripted(*script(item)))
    with pytest.raises(GateError, match="stated reason"):
        pipeline.worked_example(run.id, sid, LOCAL, client=Scripted())
    run, second, again = pipeline.worked_example(run.id, sid, LOCAL, actor=BY, rerun_reason="step 3 misread the row", client=Scripted(*script(item)))
    assert second != first and again.number == 2 and again.rerun_reason == "step 3 misread the row" and again.item_id == item.item_id
    assert set(run.worked_examples) == {first, second}


def test_sending_it_off_the_machine_needs_consent_and_is_recorded(pipeline, tmp_path):
    run, sid, items, item = items_run(pipeline, tmp_path / "b")
    remote = Scripted(*script(item))
    remote.leaves_machine = True
    with pytest.raises(ConsentRequired, match="private answer"):
        pipeline.worked_example(run.id, sid, LOCAL, client=remote)
    run, _, example = pipeline.worked_example(run.id, sid, LOCAL, actor=BY, consent_by=BY, client=remote)
    assert [c["by"] for c in example.consent] == [BY]


def test_items_without_a_direct_question_get_no_example(pipeline, tmp_path):
    run, sid, items = with_items(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    assert choose_item(items.model_copy(update={"items": [i for i in items.items if i.family is not Family.DIRECT]}), "seed") is None
    run, review, packet, _ = pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY)
    assert packet.no_example is None and packet.worked_example is None  # direct questions exist; nobody asked for an example
    page = render_packet_html(packet.model_copy(update={"no_example": "These items have no direct question."}))
    assert "These items have no direct question." in page and 'id="worked-example"' not in page


def test_any_dataset_works_the_same_way(pipeline, tmp_path):
    run, sid, items = with_items(pipeline, write_pair_bundle(tmp_path / "b"), "template")
    item = choose_item(items, items.digest())
    assert item is not None
    run, _, example = pipeline.worked_example(run.id, sid, LOCAL, actor=BY, client=Scripted(*script(item)))
    assert example.status == "finished"
    seen = {s.tool: s.observation for s in example.steps}
    assert "records.jsonl, line " in seen["read_evidence"] and "this episode has no text" in seen["read_cut"]
    assert " at t=" in seen["read_question"] and " at 31507" not in seen["read_question"]  # a reading by its time, not a step's id


# ------------------------------------------------------------------ the packet


def with_example(p, root, last=None):
    run, sid, items, item = items_run(p, root)
    run, example_id, example = p.worked_example(run.id, sid, LOCAL, actor=BY, client=Scripted(*script(item, last)))
    return run, sid, items, item, example_id, example


def test_the_packet_shows_it_blind_and_says_it_replaces_nothing(pipeline, tmp_path):
    run, sid, items, item, example_id, example = with_example(pipeline, tmp_path / "b")
    run, review, packet, _ = pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY, options=ReviewOptions(census=True), example=example_id)
    assert review.worked_example == example_id and packet.worked_example == to_view(example)
    page = render_packet_html(packet)
    assert page.count('id="worked-example"') == 1 and "<script" not in page
    assert "in no way a replacement for your review" in page and "Please judge this question yourself" in page
    assert page.count('<p class="note">') == 1 and f'href="#{item.item_id}"' in page  # that question's card repeats it
    body = packet.model_dump_json() + page
    assert "scripted-1" not in body and "local" not in packet.worked_example.model_dump_json()  # no provider, no model
    assert pipeline.review(run.id, review.review_id)[1].digest() == review.packet_digest  # rebuilt the same, example included


def test_the_example_never_touches_the_form_or_the_decision(pipeline, tmp_path):
    run, sid, items, item, example_id, _ = with_example(pipeline, tmp_path / "b", None)
    run, review, packet, _ = pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY, options=ReviewOptions(census=True), example=example_id)
    assert item.item_id in review.sampled_ids()  # the question stays in the review
    folder = write_packet(packet, tmp_path / "packet")[0].parent
    ws = openpyxl.load_workbook(folder / "form.xlsx")["Judgments"]
    column = next(c.column_letter for c in ws[1] if c.value == "judgment")
    judgments = [c.value for c in ws[column][1:]]
    assert judgments == [None] * len(packet.items)  # nothing pre-filled
    assert all(r["judgment"] == "" for r in json.loads((folder / "form.json").read_text(encoding="utf-8"))["judgments"])
    run, decision = submit(pipeline, run.id, review, judge=ok)
    assert {j.item_id for j in decision.judgments} == set(review.sampled_ids())  # the reviewer's, every one


def test_a_failed_or_stale_example_cannot_go_in_a_packet(pipeline, tmp_path):
    run, sid, items, item = items_run(pipeline, tmp_path / "b")
    bad = final("never opened")
    run, failed_id, _ = pipeline.worked_example(run.id, sid, LOCAL, actor=BY, client=Scripted(*script(item, bad), bad))
    with pytest.raises(GateError, match="failed"):
        pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY, example=failed_id)
    with pytest.raises(Exception, match="no worked example"):
        pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY, example="example-nope")
    run, good_id, _ = pipeline.worked_example(run.id, sid, LOCAL, actor=BY, rerun_reason="the first failed", client=Scripted(*script(item)))
    path = pipeline.store._artifact_path(run.id, run.attempt, good_id)
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["item_set_digest"] = "something else"
    path.write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(Exception, match="does not match the digest"):
        pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY, example=good_id)


def test_receipts_name_the_model_privately_and_the_datasheet_says_it_was_shown(pipeline, tmp_path):
    run, sid, items, item, example_id, _ = with_example(pipeline, tmp_path / "b")
    run, review, _, _ = pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY, options=ReviewOptions(census=True), example=example_id)
    run, _ = submit(pipeline, run.id, review)
    run, package, folder = pipeline.package(run.id, sid)
    assert verify_package(folder) == []
    public = "".join(p.read_text(encoding="utf-8") for p in (folder / "public").rglob("*") if p.is_file())
    assert "scripted-1" not in public and "Worked example shown to the reviewer" in public
    private = json.loads((folder / "private" / "receipts.json").read_text(encoding="utf-8"))
    assert private["worked_examples"][example_id]["label"] == "local scripted-1" and private["reviews"][0]["worked_example"] == example_id


def test_cli_makes_shows_and_uses_an_example(pipeline, tmp_path, capsys, monkeypatch):
    run, sid, items, item = items_run(pipeline, tmp_path / "b")
    runs = ["--runs", str(pipeline.store.root)]
    client = Scripted(*script(item))
    monkeypatch.setattr("traceforge.run.pipeline.make_client", lambda options: client)
    assert cli([*runs, "worked-example", run.id, sid, "--provider", "local", "--model", "scripted-1", "--by", BY]) == 0
    out = capsys.readouterr().out
    example_id = next(iter(pipeline.store.load(run.id).worked_examples))
    assert f"request-review ... --example {example_id}" in out and "judgment: acceptable" in out
    assert cli([*runs, "show-example", run.id]) == 0
    assert "I will use read_rubric." in capsys.readouterr().out
    assert cli([*runs, "worked-example", run.id, sid, "--provider", "local", "--model", "scripted-1"]) == 2  # no reason to rerun
    capsys.readouterr()
    assert cli([*runs, "request-review", run.id, sid, "--route", "self", "--by", BY, "--census", "--example", example_id]) == 0
