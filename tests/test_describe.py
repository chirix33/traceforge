import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from test_chronocti_adapter import make_bundle as make_cti_bundle
from test_freeze import frozen, to_families_approved
from test_run import BY, CONSISTENT_ROWS, clock, sim_bundle
from traceforge.capability import Family
from traceforge.describe import (
    ClaudeClient,
    DescribeOptions,
    DescriptionSet,
    LLMError,
    LLMRequest,
    LLMResponse,
    LocalServerClient,
    TemplateWriter,
    build_projection,
    check,
    describe_episode,
    record_text,
    response_schema,
)
from traceforge.config import load_env
from traceforge.describe import OpenAIClient
from traceforge.describe.prompt import FINDING_LIMIT, PROMPT_VERSION
from traceforge.freeze import fact_index, public_views
from traceforge.ingest import ingest
from traceforge.run import ConsentRequired, DescribeInterrupted, InvalidTransition, Pipeline, RunState, RunStore
from traceforge.run.__main__ import main as cli

TEMPLATE = DescribeOptions(provider="template", model="template-v1")


def projections(dataset, families=None):
    plan, _ = frozen(dataset, families)
    views = public_views(dataset, plan)
    return {eid: build_projection(v, dataset.vocabulary, TEMPLATE) for eid, v in views.items()}, views


@pytest.fixture
def driving(tmp_path):
    ds = ingest(sim_bundle(tmp_path / "b")).dataset
    (p,), _ = [list(x.values()) for x in projections(ds)]
    return p


@pytest.fixture
def reports(tmp_path):
    """Order-only episodes frozen without predictive, so nothing is cut."""
    ds = ingest(make_cti_bundle(tmp_path / "c", rows=CONSISTENT_ROWS)).dataset
    return projections(ds, families={Family.DIRECT, Family.EXPLANATION, Family.CLARIFICATION})[0]


def template_output(p):
    return json.loads(TemplateWriter().complete(LLMRequest("", record_text(p), response_schema(), 100)).text)


def problems(p, out):
    return check(p, json.dumps(out))[1]


# ------------------------------------------------------------------ projection


def test_projection_uses_the_focus_hint_and_only_public_facts(tmp_path, driving):
    assert [(f.entity, f.quantity) for f in driving.focus] == [("car", "forward_velocity")]
    assert len(driving.units) == 11 and all(u.required[0].startswith("step:") for u in driving.units)
    assert set(driving.context) == {"setting", "coordinate_convention", "controller"}
    ds = ingest(sim_bundle(tmp_path / "x")).dataset
    _, views = projections(ds)
    (view,) = views.values()
    assert set(driving.facts) <= set(fact_index(view.episode))  # nothing outside the public view


def test_focus_override_and_automatic_choice(tmp_path):
    ds = ingest(sim_bundle(tmp_path / "b")).dataset
    _, views = projections(ds)
    (view,) = views.values()
    chosen = build_projection(view, {}, DescribeOptions(provider="template", model="t", focus=[{"entity": "car", "quantity": "position"}]))
    assert [(f.entity, f.quantity) for f in chosen.focus] == [("car", "position")]
    view.episode.metadata.pop("description_focus")
    auto = build_projection(view, {}, DescribeOptions(provider="template", model="t", max_focus=2))
    assert len(auto.focus) == 2 and all(f.entity for f in auto.focus)


def test_ordinal_units_follow_the_time_order(reports):
    r1 = reports["r-1"]
    assert [u.unit_id for u in r1.units] == ["group-1", "group-2"]
    assert r1.units[0].required == ["event:T1566"]
    assert set(r1.units[1].required) == {"event:T1059", "event:T1204"}  # overlap: one group


def test_a_cut_episode_projects_only_its_public_prefix(tmp_path):
    ds = ingest(make_cti_bundle(tmp_path / "c", rows=CONSISTENT_ROWS)).dataset
    cut = projections(ds)[0]["r-1"]  # predictive approved: r-1 is cut after its first group
    assert {k for k, f in cut.facts.items() if f.kind == "event"} == {"event:T1566"}
    assert not any(f.kind == "relation" for f in cut.facts.values())


# ------------------------------------------------------------------ validators: timed


def test_template_descriptions_pass(driving, reports):
    assert problems(driving, template_output(driving)) == []
    for p in reports.values():
        assert problems(p, template_output(p)) == []


def test_schema_and_unit_identity(driving):
    assert "response schema" in check(driving, "not json")[1][0]
    out = template_output(driving)
    out["units"] = out["units"][::-1]
    assert "in order" in problems(driving, out)[0]


def test_numbers_must_come_from_bound_facts(driving):
    out = template_output(driving)
    u = out["units"][3]
    reading = driving.facts[driving.units[3].required[1]].value
    u["text"] = u["text"].replace(f"{reading:.6g}", f"{reading + 1:.6g}")
    found = problems(driving, out)
    assert any("is not in any bound fact" in x for x in found) and any("full reading" in x for x in found)

    out = template_output(driving)
    out["units"][3]["text"] = out["units"][3]["text"].replace(f"{reading:.6g}", f"{reading:.4g}")
    assert problems(driving, out) != []  # four significant figures is too coarse to be supported


def test_unit_frame_and_series_name_are_required(driving):
    out = template_output(driving)
    out["units"][2]["text"] = out["units"][2]["text"].replace(" m/s", "")
    assert any("give the unit 'm/s'" in x for x in problems(driving, out))
    out = template_output(driving)
    out["units"][2]["text"] = out["units"][2]["text"].replace("(world)", "")
    assert any("frame 'world'" in x for x in problems(driving, out))
    out = template_output(driving)
    out["units"][2]["text"] = out["units"][2]["text"].replace("forward_velocity", "speed")
    assert any("name the focus series" in x for x in problems(driving, out))


def test_direction_claims_are_checked(driving):
    out = template_output(driving)
    i = 5
    prev, cur = driving.units[i - 1].required, driving.units[i].required
    v0, v1 = driving.facts[prev[1]].value, driving.facts[cur[1]].value
    wrong = "decreases" if v1 > v0 else "increases"
    right = "increases" if v1 > v0 else "decreases"
    u = out["units"][i]
    u["text"] = u["text"].rstrip(".") + f", {wrong}."
    assert any("readings" in x for x in problems(driving, out))  # only one reading bound
    u["bindings"] = [*cur, *prev]
    assert any("the bound readings do not show" in x for x in problems(driving, out))
    u["text"] = u["text"].replace(wrong, right)
    assert problems(driving, out) == []


def test_causal_and_future_wording(driving):
    out = template_output(driving)
    out["units"][1]["text"] = out["units"][1]["text"].rstrip(".") + " because of friction."
    assert any("causal" in x for x in problems(driving, out))
    out = template_output(driving)
    out["summary"]["text"] += " The car will stop."
    assert any("future" in x for x in problems(driving, out))
    push = next(k for k, f in driving.facts.items() if f.kind == "event" and f.scheduled)
    out["summary"]["text"] = out["summary"]["text"].replace("The car will stop.", "A brake is scheduled and will act.")
    out["summary"]["bindings"].append(push)
    assert not any("future" in x for x in problems(driving, out))


def test_bindings_must_exist_be_unique_local_and_complete(driving):
    def broken(change):
        out = template_output(driving)
        change(out["units"][4])
        return problems(driving, out)

    assert any("unknown binding" in x for x in broken(lambda u: u["bindings"].append("observation:nope")))
    assert any("repeated" in x for x in broken(lambda u: u["bindings"].append(u["bindings"][0])))
    assert any("another unit" in x for x in broken(lambda u: u["bindings"].append(driving.units[8].required[1])))
    assert any("must bind" in x for x in broken(lambda u: u["bindings"].pop()))
    long = broken(lambda u: u.__setitem__("text", u["text"] + " x" * 80))
    assert any("limit 140" in x for x in long)


# ------------------------------------------------------------------ validators: order-only


def test_ordinal_naming_and_relation_wording(reports):
    r1 = reports["r-1"]
    out = template_output(r1)
    out["units"][0]["text"] = "An initial step occurs."
    assert any("name the event" in x for x in problems(r1, out))
    out = template_output(r1)
    out["units"][1]["bindings"] = list(r1.units[1].required)  # drop the relations it cites
    found = problems(r1, out)
    assert any("'before' relation" in x for x in found) and any("overlap or concurrent" in x for x in found)


# ------------------------------------------------------------------ the describe loop


class Scripted:
    provider, model, leaves_machine = "scripted", "scripted-1", False

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, LLMResponse) else LLMResponse(item, self.model, "end_turn")


def test_one_repair_with_the_finding(driving):
    good = json.dumps(template_output(driving))
    bad = json.loads(good)
    bad["units"][0]["text"] += " Because physics."
    client = Scripted(json.dumps(bad), good)
    result = describe_episode(driving, client, TEMPLATE)
    assert (result.status, result.repaired, len(result.attempts)) == ("accepted", True, 2)
    assert "causal" in result.attempts[0].finding and result.attempts[1].finding is None
    repair = client.requests[1].system
    assert "Validation finding:" in repair and len(repair.split("Validation finding: ")[1].split("\n")[0]) <= FINDING_LIMIT
    assert client.requests[0].user == client.requests[1].user  # same record, only the instructions change


def test_rejected_after_one_repair_and_declines_are_not_repaired(driving):
    result = describe_episode(driving, Scripted("{}", "{}"), TEMPLATE)
    assert (result.status, len(result.attempts)) == ("rejected", 2)
    declined = describe_episode(driving, Scripted(LLMResponse(None, "m", "refusal:cyber")), TEMPLATE)
    assert (declined.status, len(declined.attempts)) == ("rejected", 1)
    assert "declined" in declined.attempts[0].finding
    cut = describe_episode(driving, Scripted(LLMResponse('{"summary"', "m", "max_tokens"), "{}"), TEMPLATE)
    assert "token limit" in cut.attempts[0].finding


def test_transport_errors_propagate(driving):
    with pytest.raises(LLMError):
        describe_episode(driving, Scripted(LLMError("down", True)), TEMPLATE)


# ------------------------------------------------------------------ clients


class FakeAnthropic:
    """Stands in for anthropic.Anthropic(); records the call and returns a canned message."""

    def __init__(self, text='{"x": 1}', stop_reason="end_turn", error=None):
        self.calls = []
        self.text, self.stop_reason, self.error = text, stop_reason, error
        self.messages = SimpleNamespace(create=lambda **kw: self._create("messages", kw))
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: self._create("beta", kw)))

    def _create(self, path, kwargs):
        self.calls.append((path, kwargs))
        if self.error:
            raise self.error
        return SimpleNamespace(
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=self.text)],
            model=kwargs["model"],
            stop_reason=self.stop_reason,
            stop_details=SimpleNamespace(category="cyber") if self.stop_reason == "refusal" else None,
            usage=SimpleNamespace(model_dump=lambda **_: {"input_tokens": 10, "output_tokens": 5}),
            _request_id="req_1",
        )


def test_claude_client_request_shape():
    fake = FakeAnthropic()
    client = ClaudeClient("claude-opus-5-5", effort="medium", client=fake)
    response = client.complete(LLMRequest("sys", "user", {"type": "object"}, 16000))
    path, kw = fake.calls[0]
    assert path == "beta" and kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["output_config"] == {"format": {"type": "json_schema", "schema": {"type": "object"}}, "effort": "medium"}
    assert kw["system"] == "sys" and kw["messages"] == [{"role": "user", "content": "user"}]
    assert "temperature" not in kw and "thinking" not in kw
    assert (response.text, response.served_model, response.request_id) == ('{"x": 1}', "claude-opus-5-5", "req_1")

    fake = FakeAnthropic()
    ClaudeClient("claude-haiku-5-5", client=fake).complete(LLMRequest("s", "u", {}, 100))
    assert fake.calls[0][0] == "messages" and "fallbacks" not in fake.calls[0][1]


def test_claude_refusal_and_errors():
    refused = ClaudeClient("claude-opus-5-5", client=FakeAnthropic(stop_reason="refusal")).complete(LLMRequest("s", "u", {}, 1))
    assert refused.text is None and refused.stop_reason == "refusal:cyber"
    response = httpx2.Response(401, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    bad_key = FakeAnthropic(error=anthropic.AuthenticationError("bad key", response=response, body=None))
    with pytest.raises(LLMError, match="ant auth login") as exc:
        ClaudeClient("claude-opus-5-5", client=bad_key).complete(LLMRequest("s", "u", {}, 1))
    assert exc.value.retryable is False
    offline = FakeAnthropic(error=anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com")))
    with pytest.raises(LLMError) as exc:
        ClaudeClient("claude-opus-5-5", client=offline).complete(LLMRequest("s", "u", {}, 1))
    assert exc.value.retryable is True


def test_local_server_client_against_a_real_http_server():
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            body = json.dumps({"id": "c1", "model": "qwen3-8b", "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}], "usage": {"total_tokens": 3}})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = LocalServerClient("qwen3-8b", base_url=f"http://127.0.0.1:{server.server_port}")
        assert client.leaves_machine is False
        response = client.complete(LLMRequest("sys", "user", {"type": "object"}, 512))
        assert "chat_template_kwargs" not in seen["body"]  # server default unless asked
        LocalServerClient("qwen3-8b", base_url=f"http://127.0.0.1:{server.server_port}", thinking=False).complete(
            LLMRequest("sys", "user", {"type": "object"}, 512)
        )
    finally:
        server.shutdown()
    assert seen["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen["path"] == "/v1/chat/completions"
    assert seen["body"]["response_format"]["json_schema"]["schema"] == {"type": "object"}
    assert seen["body"]["messages"][0] == {"role": "system", "content": "sys"}
    assert (response.text, response.served_model, response.stop_reason) == ("{}", "qwen3-8b", "stop")
    assert LocalServerClient("m", base_url="http://gpu-box.example:8000").leaves_machine is True
    with pytest.raises(LLMError, match="could not reach"):
        LocalServerClient("m", base_url="http://127.0.0.1:9", timeout_s=2).complete(LLMRequest("s", "u", {}, 1))


# ------------------------------------------------------------------ pipeline + CLI


@pytest.fixture
def pipeline(tmp_path):
    return Pipeline(RunStore(tmp_path / "runs"), clock=clock())


def frozen_run(p, bundle):
    run = to_families_approved(p, bundle)
    return p.freeze(run.id, actor=BY)


def test_describe_a_frozen_run_with_the_template(pipeline, tmp_path):
    run = frozen_run(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    run, described = pipeline.describe(run.id, TEMPLATE, actor=BY)
    assert run.state is RunState.DESCRIBED
    assert {e.status for e in described.episodes.values()} == {"accepted"} and len(described.episodes) == 2
    assert described.consent == [] and run.history[-1].detail["accepted"] == 2
    with pytest.raises(InvalidTransition):
        pipeline.describe(run.id, TEMPLATE)


def test_consent_is_required_before_data_leaves_the_machine(pipeline, tmp_path):
    run = frozen_run(pipeline, sim_bundle(tmp_path / "b"))
    remote = Scripted(json.dumps({}))
    remote.leaves_machine, remote.provider = True, "claude"
    options = DescribeOptions(provider="claude", model="claude-opus-5-5", effort="medium")
    with pytest.raises(ConsentRequired, match="Anthropic API"):
        pipeline.describe(run.id, options, client=remote)
    assert remote.requests == []  # nothing was sent
    run, described = pipeline.describe(run.id, options, consent_by=BY, client=Scripted("{}", "{}"))
    # the scripted stand-in stays local, so no consent entry is recorded for it
    assert described.consent == []


def test_limit_resume_and_parallel_sets(pipeline, tmp_path):
    run = frozen_run(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    run, d = pipeline.describe(run.id, DescribeOptions(provider="template", model="template-v1", limit=1))
    assert run.state is RunState.FROZEN and len(d.episodes) == 1
    other = DescribeOptions(provider="template", model="template-v1", max_focus=3)  # other settings: another set
    run, d2 = pipeline.describe(run.id, other)
    assert run.state is RunState.DESCRIBED and len(d2.episodes) == 2
    run, d = pipeline.describe(run.id, TEMPLATE)  # the first set resumes where it stopped
    assert len(d.episodes) == 2
    sets = pipeline.descriptions(run.id)
    assert set(sets) == {TEMPLATE.set_id(PROMPT_VERSION), other.set_id(PROMPT_VERSION)} == set(run.description_sets)
    with pytest.raises(InvalidTransition, match="already described with these settings"):
        pipeline.describe(run.id, TEMPLATE)


def test_interruption_keeps_progress(pipeline, tmp_path):
    bundle = make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS)
    run = frozen_run(pipeline, bundle)
    ds = ingest(bundle).dataset
    first = next(iter(projections(ds)[0].values()))
    client = Scripted(json.dumps(template_output(first)), LLMError("connection reset", True))
    with pytest.raises(DescribeInterrupted, match="1 episodes kept"):
        pipeline.describe(run.id, TEMPLATE, client=client)
    run = pipeline.store.load(run.id)
    assert run.state is RunState.FROZEN and run.history[-1].kind == "describe-interrupted"
    stored = pipeline.descriptions(run.id)[TEMPLATE.set_id(PROMPT_VERSION)]
    assert isinstance(stored, DescriptionSet) and len(stored.episodes) == 1
    run, d = pipeline.describe(run.id, TEMPLATE)
    assert run.state is RunState.DESCRIBED and len(d.episodes) == 2


def test_cli_describe(tmp_path, capsys):
    store = RunStore(tmp_path / "runs")
    run = frozen_run(Pipeline(store), sim_bundle(tmp_path / "b"))
    runs = ["--runs", str(tmp_path / "runs")]
    assert cli([*runs, "describe", run.id, "--provider", "local"]) == 2
    assert "--model is required" in capsys.readouterr().err
    assert cli([*runs, "--env-file", str(tmp_path / "none.env"), "describe", run.id, "--provider", "openai"]) == 2
    assert "OpenAI API" in capsys.readouterr().err  # refused for consent before any request
    assert cli([*runs, "describe", run.id, "--provider", "template", "--by", BY]) == 0
    out = capsys.readouterr().out
    assert "described" in out and "'accepted': 1" in out


# ------------------------------------------------------------------ OpenAI, settings, .env


def fake_openai(status=200, payload=None, location=None):
    """A local stand-in for the Responses API; returns (base url, what it received)."""
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["auth"] = self.headers.get("Authorization")
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(status)
            if location:
                self.send_header("Location", location)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload or {}).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/v1/responses", seen


def openai(url, **kw):
    client = OpenAIClient("gpt-5.6-sol", api_key="sk-test", **kw)
    client.endpoint = url
    return client


def completed(text):
    return {
        "id": "resp_1",
        "model": "gpt-5.6-sol",
        "status": "completed",
        "output": [{"type": "reasoning"}, {"type": "message", "content": [{"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": 9, "output_tokens": 4},
    }


def test_openai_request_shape_and_answer():
    server, url, seen = fake_openai(payload=completed("{}"))
    try:
        response = openai(url).complete(LLMRequest("sys", "user", {"type": "object"}, 2048))
    finally:
        server.shutdown()
    body = seen["body"]
    assert seen["auth"] == "Bearer sk-test"
    assert body["store"] is False and body["tools"] == [] and body["reasoning"] == {"effort": "medium"}
    assert (body["instructions"], body["input"], body["max_output_tokens"]) == ("sys", "user", 2048)
    assert body["text"]["format"] == {"type": "json_schema", "name": "trace_description", "strict": True, "schema": {"type": "object"}}
    assert "temperature" not in body
    assert (response.text, response.served_model, response.stop_reason, response.request_id) == ("{}", "gpt-5.6-sol", "completed", "resp_1")


def test_openai_incomplete_refusal_and_errors():
    cut = {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "output": []}
    refused = {"status": "completed", "output": [{"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}]}
    for payload, stop in ((cut, "max_tokens"), (refused, "refusal")):
        server, url, _ = fake_openai(payload=payload)
        try:
            response = openai(url).complete(LLMRequest("s", "u", {}, 1))
        finally:
            server.shutdown()
        assert response.stop_reason == stop and response.text is None
    server, url, _ = fake_openai(status=401, payload={"error": {"message": "Incorrect API key"}})
    try:
        with pytest.raises(LLMError, match="rejected the key") as exc:
            openai(url).complete(LLMRequest("s", "u", {}, 1))
    finally:
        server.shutdown()
    assert exc.value.retryable is False
    server, url, _ = fake_openai(status=302, location="http://example.com/steal")
    try:
        with pytest.raises(LLMError, match="302"):
            openai(url).complete(LLMRequest("s", "u", {}, 1))  # redirects are never followed
    finally:
        server.shutdown()


def test_openai_without_a_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="OPENAI_API_KEY"):
        OpenAIClient("gpt-5.6-sol").complete(LLMRequest("s", "u", {}, 1))


def test_settings_identity_and_validation():
    a = DescribeOptions(provider="openai", model="gpt-5.6-sol", effort="medium")
    assert a.set_id(PROMPT_VERSION) == a.model_copy(update={"limit": 5}).set_id(PROMPT_VERSION)
    assert a.set_id(PROMPT_VERSION) != a.model_copy(update={"model": "other"}).set_id(PROMPT_VERSION)
    assert a.label() == "openai gpt-5.6-sol (medium)"
    assert a.set_id(PROMPT_VERSION) == "desc-b0f4c5d4f6da"  # ids of existing sets must not drift
    assert a.set_id(PROMPT_VERSION) == a.model_copy(update={"timeout_s": 30.0}).set_id(PROMPT_VERSION)
    with pytest.raises(ValueError, match="Claude effort"):
        DescribeOptions(provider="claude", model="claude-opus-5-5", effort="minimal")
    local = DescribeOptions(provider="local", model="qwen3.6-27b")
    off = local.model_copy(update={"thinking": False})
    assert len({local.set_id(PROMPT_VERSION), off.set_id(PROMPT_VERSION), local.model_copy(update={"thinking": True}).set_id(PROMPT_VERSION)}) == 3
    assert off.label() == "local qwen3.6-27b (no thinking)"
    with pytest.raises(ValueError, match="local servers and Ollama only"):
        DescribeOptions(provider="openai", model="gpt-5.6-sol", thinking=False)


def test_env_file_loads_names_without_overriding(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# keys\nexport TF_TEST_A="quoted value"\nTF_TEST_B=plain\nTF_TEST_C=kept\nnot a line\n', encoding="utf-8")
    monkeypatch.setenv("TF_TEST_C", "from environment")
    for name in ("TF_TEST_A", "TF_TEST_B"):
        monkeypatch.delenv(name, raising=False)
    assert load_env(env) == ["TF_TEST_A", "TF_TEST_B"]
    import os

    assert os.environ["TF_TEST_A"] == "quoted value" and os.environ["TF_TEST_C"] == "from environment"
    for name in ("TF_TEST_A", "TF_TEST_B"):
        monkeypatch.delenv(name)
    assert load_env(tmp_path / "missing.env") == []
