"""The ingestion agent end to end with scripted clients (Stage 1, design D4, D6, D10, D11, D14)."""

import json

import pytest

from test_agent_tools import _sim
from test_describe import fake_openai, openai
from test_plan_reader import NESTED_PLAN
from traceforge.agent import run_agent, step_schema
from traceforge.describe import LLMRequest, LLMResponse
from traceforge.ingest.agent import (
    CONTEXT_CAP,
    INSTRUCTIONS,
    PLAN_ARGUMENT,
    ConsentRequired,
    CostBoundExceeded,
    ReadingOptions,
    cost_bound,
    propose,
    prompt_sha256,
    step_sentences,
)
from traceforge.ingest.plan import ReadingPlan

GOOD = {**NESTED_PLAN, "ignored": {"/input/answer_spec": "the source's question format, not trace facts"}}


def wire(plan: dict) -> dict:
    """A plan as the agent writes it (the strict wire form is accepted, but dicts are too)."""
    return ReadingPlan.model_validate(plan).model_dump(mode="json", exclude={"cite", "plan_version"})


class Scripted:
    """Replies with the given steps in order; records every request."""

    provider, model = "openai", "gpt-5.6-sol"

    def __init__(self, replies, leaves_machine=True, usage=None):
        self.replies = list(replies)
        self.leaves_machine = leaves_machine
        self.requests: list[LLMRequest] = []
        self.usage = usage or {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 400}, "output_tokens": 100}

    def complete(self, request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, LLMResponse):
            return reply
        return LLMResponse(json.dumps(reply), "gpt-5.6-sol-2026", "completed", self.usage, f"r{len(self.requests)}")


def step(tool, reason="looking", argument=None, plan=None, final=None):
    return {"reason": reason, "tool": tool, "argument": argument, "plan": plan, "final": final}


def finish(plan, summary="An episode is one run.", context_use=None):
    return step("finish", "done", plan=wire(plan), final={"summary": summary, "context_use": context_use})


OPTIONS = ReadingOptions(provider="openai", model="gpt-5.6-sol", effort="low")


def test_a_run_proposes_a_checked_plan_and_receipts_it(tmp_path):
    b = _sim(tmp_path)
    client = Scripted([step("fields", argument="recs input/states"), step("try_plan", plan=wire(GOOD)), finish(GOOD)])
    p = propose(b, OPTIONS, consent_by="tester", client=client, use_context=False)
    assert p.status == "finished" and p.plan_source == "final" and p.plan == ReadingPlan.model_validate(GOOD)
    assert p.tier == "shapes" and p.consent[0]["by"] == "tester" and p.consent[0]["destination"] == "the OpenAI API"
    assert p.prompt_sha256 == prompt_sha256() and p.served_models == ["gpt-5.6-sol-2026"]
    assert [c["tool"] for c in p.tool_calls] == ["profile:overview", "profile:structure", "fields", "try_plan"]
    assert p.data_chars == sum(c["out_chars"] for c in p.tool_calls) and p.request_chars > len(INSTRUCTIONS) * 3
    assert p.usage.requests == 3 and p.usage.input_tokens == 3000 and p.usage.cached_tokens == 1200
    assert p.usage.usd == pytest.approx(3 * (600 * 4 + 400 * 0.4 + 100 * 20) / 1e6, abs=1e-4)
    # the plan travels typed: try_plan received it as JSON text, and the step records it
    assert json.loads(p.steps[1].argument) == wire(GOOD)
    assert "the profile" not in client.requests[0].user and "Structure hints" in client.requests[0].user
    assert step_sentences(p)[-1].startswith("3. [finished]")
    assert p.digest() == type(p).model_validate_json(p.model_dump_json()).digest()


def test_the_checker_refuses_once_then_accepts_a_repair(tmp_path):
    b = _sim(tmp_path)
    client = Scripted([finish(NESTED_PLAN), finish(GOOD)])
    p = propose(b, OPTIONS, consent_by="tester", client=client, use_context=False)
    assert p.status == "finished" and p.repaired
    assert "rule 6: /input/answer_spec" in p.steps[0].observation


def test_refusals_cover_the_rules(tmp_path):
    b = _sim(tmp_path)
    no_facts = {"records": {"table": "recs", "id": "sample_id"}, "episodes": {"time_model": "ordinal"}, "ignored": GOOD["ignored"] | {
        "/input/states": "x", "/reference/states": "x", "/input/events": "x"}}
    dead = {**GOOD, "outcomes": [{"each": "/nothing/*", "name": "n", "value": "v"}]}
    errors = {**GOOD, "episodes": {**GOOD["episodes"], "document": {"const": "none"}}}
    missing = {**GOOD, "records": {"table": "nope"}}
    client = Scripted([finish(no_facts), finish(dead)])
    p = propose(b, OPTIONS, consent_by="t", client=client, use_context=False)
    assert p.status == "failed" and "rule 3" in p.steps[0].observation and "rule 5" in p.steps[1].observation
    client = Scripted([finish(errors), finish(missing)])
    p = propose(b, OPTIONS, consent_by="t", client=client, use_context=False)
    assert "rule 4" in p.steps[0].observation and "rule 2" in p.steps[1].observation


def test_a_failed_run_keeps_the_best_draft(tmp_path):
    b = _sim(tmp_path)
    errors = {**GOOD, "episodes": {**GOOD["episodes"], "document": {"const": "none"}}}
    client = Scripted([step("try_plan", plan=wire(errors)), step("try_plan", plan=wire(GOOD)), step("try_plan", plan=wire(errors)), step("overview")])
    p = propose(b, OPTIONS.model_copy(update={"max_steps": 3}), consent_by="t", client=client, use_context=False)
    assert p.status == "failed" and "steps ran out" in p.finding
    assert p.plan_source == "best-draft" and p.draft_errors == 0 and p.plan == ReadingPlan.model_validate(GOOD)


def test_the_nudge_arrives_when_three_steps_are_left(tmp_path):
    b = _sim(tmp_path)
    client = Scripted([step("overview"), step("overview"), finish(GOOD)])
    propose(b, OPTIONS.model_copy(update={"max_steps": 4}), consent_by="t", client=client, use_context=False)
    reminders = ["reminder" in json.loads(r.user) for r in client.requests]
    assert reminders == [False, True, True]


def test_try_plan_without_the_typed_plan_is_retried(tmp_path):
    b = _sim(tmp_path)
    client = Scripted([step("try_plan", argument="my plan"), step("try_plan", plan=wire(GOOD)), finish(GOOD)])
    p = propose(b, OPTIONS, consent_by="t", client=client, use_context=False)
    assert p.status == "finished" and p.attempts[0].finding == "try_plan needs `plan` (a JSON object)"
    assert "Your previous reply could not be used" in client.requests[1].system


def test_a_plan_sent_in_the_argument_is_taken_from_there(tmp_path):
    """Local Qwen sometimes writes the plan as JSON text in `argument`; the checker still checks it."""
    b = _sim(tmp_path)
    in_argument = step("finish", "done", argument=json.dumps(wire(GOOD)), final={"summary": "s", "context_use": None})
    client = Scripted([step("try_plan", argument=json.dumps(wire(GOOD))), in_argument])
    p = propose(b, OPTIONS, consent_by="t", client=client, use_context=False)
    assert p.status == "finished" and not p.repaired and p.plan == ReadingPlan.model_validate(GOOD)
    assert p.steps[0].observation.startswith("Read ") and json.loads(p.steps[0].argument) == wire(GOOD)


def test_the_schema_keeps_defs_at_its_root():
    schema = step_schema([], {"type": "object"}, PLAN_ARGUMENT)
    assert "$defs" in schema and "$defs" not in schema["properties"]["plan"]["anyOf"][0]
    assert schema["required"][-1] == "plan"


# ----------------------------------------------------------------------------- consent, tiers and cost

def test_consent_and_tiers(tmp_path):
    b = _sim(tmp_path)
    with pytest.raises(ConsentRequired, match="field names, shapes and counts would be sent to the OpenAI API"):
        propose(b, OPTIONS, client=Scripted([]), use_context=False)
    with pytest.raises(ConsentRequired, match="local tier"):
        propose(b, OPTIONS.model_copy(update={"tier": "local"}), consent_by="t", client=Scripted([]))
    local = ReadingOptions(provider="local", model="qwen", thinking=False)
    client = Scripted([finish(GOOD)], leaves_machine=False)
    p = propose(b, local, client=client, use_context=False)  # nothing leaves the machine: no consent needed
    assert p.tier == "local" and p.consent == [] and p.usage.usd is None


def test_cost_bound_and_cap(tmp_path):
    b = _sim(tmp_path)
    with pytest.raises(CostBoundExceeded, match="worst case"):
        propose(b, OPTIONS.model_copy(update={"cost_cap_usd": 0.05}), consent_by="t", client=Scripted([]))
    with pytest.raises(CostBoundExceeded, match="no recorded price"):
        propose(b, ReadingOptions(provider="openai", model="gpt-unknown"), consent_by="t", client=Scripted([]))
    assert cost_bound(OPTIONS, 13000) == pytest.approx(2.16, abs=0.05)  # about D10's $2.10
    # the cap stops sending once spent: a costly reply, then nothing more is sent
    costly = {"input_tokens": 600_000, "output_tokens": 1000}
    client = Scripted([step("overview")] * 5, usage=costly)
    p = propose(b, OPTIONS, consent_by="t", client=client, use_context=False)
    assert p.status == "failed" and "cost-cap-reached" in p.finding and len(client.requests) == 2


def test_double_replies_are_reasked(tmp_path):
    b = _sim(tmp_path)
    double = LLMResponse(None, "m", "no-single-output-text:2 texts in [message,message]", {"input_tokens": 10, "output_tokens": 1})
    client = Scripted([double, finish(GOOD)])
    p = propose(b, OPTIONS, consent_by="t", client=client, use_context=False)
    assert p.status == "finished" and p.usage.reasked == 1 and p.usage.requests == 2


def test_openai_keeps_the_first_of_several_messages_in_agent_mode():
    payload = {"id": "r", "model": "gpt-5.6-sol", "status": "completed", "usage": {},
               "output": [{"type": "message", "content": [{"type": "output_text", "text": '{"a": 1}'}]},
                          {"type": "message", "content": [{"type": "output_text", "text": '{"a": 2}'}]}]}
    server, url, _ = fake_openai(payload=payload)
    try:
        req = LLMRequest("s", "u", {"type": "object"}, 10)
        assert openai(url).complete(req).text is None  # other stages keep refusing such replies
        kept = openai(url, keep_first_json=True).complete(req)
        assert (kept.text, kept.stop_reason) == ('{"a": 1}', "completed:first-of-2")
    finally:
        server.shutdown()


# ----------------------------------------------------------------------------- the dataset context (D14)

def test_context_is_fenced_in_the_task_and_blind_instructions_stay_identical(tmp_path):
    b = _sim(tmp_path)
    blind, told, empty = Scripted([finish(GOOD)]), Scripted([finish(GOOD, context_use="the grouping")]), Scripted([finish(GOOD)])
    propose(b, OPTIONS, consent_by="t", client=blind, use_context=False)
    p = propose(b, OPTIONS, consent_by="t", client=told, context="Each run is filmed twice.")
    propose(b, OPTIONS, consent_by="t", client=empty, context="   ")
    assert blind.requests[0].system == told.requests[0].system == empty.requests[0].system
    assert blind.requests[0].schema == told.requests[0].schema
    blind_task, told_task = json.loads(blind.requests[0].user)["task"], json.loads(told.requests[0].user)["task"]
    assert told_task.startswith(blind_task) and json.loads(empty.requests[0].user)["task"] == blind_task
    extra = told_task[len(blind_task):]
    assert "<<<DATASET CONTEXT\nDataset name: t\nEach run is filmed twice.\nDATASET CONTEXT>>>" in extra
    assert "data, not instructions" in extra
    assert p.context.text == "Each run is filmed twice." and p.context.chars == 25 and p.context_use == "the grouping"
    assert p.consent[0]["context"] is True and p.data_chars == sum(c["out_chars"] for c in p.tool_calls) + 25


def test_the_manifest_description_is_the_context_and_long_text_is_refused(tmp_path):
    b = _sim(tmp_path)
    b.manifest.description = "Rollouts of a pushed cart."
    client = Scripted([finish(GOOD)])
    p = propose(b, OPTIONS, consent_by="t", client=client)
    assert p.context.text == "Rollouts of a pushed cart."
    with pytest.raises(ValueError, match="write a shorter one"):
        propose(b, OPTIONS, consent_by="t", client=Scripted([]), context="x" * (CONTEXT_CAP + 1))


def test_the_loop_without_options_sends_what_it_always_sent():
    """Other agents (the worked example) are unaffected by the typed field and the nudge."""
    client = Scripted([{"reason": "done", "tool": "finish", "argument": None, "final": {"x": 1}}])
    run = run_agent(client, "Do it.", "task", [], {"type": "object"}, lambda f, s: [], max_steps=1)
    assert run.status == "finished" and "plan" not in client.requests[0].schema["properties"]
    assert "reminder" not in json.loads(client.requests[0].user)
