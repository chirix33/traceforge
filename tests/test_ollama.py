import io
import json
import urllib.error

import pytest

from traceforge.describe import DescribeOptions, LLMError, LLMRequest, OllamaCloudClient, make_client
from traceforge.link import LinkOptions

REQUEST = LLMRequest(system="Do the task.", user="the record", schema={"type": "object"}, max_tokens=99)
ANSWER = {"model": "gpt-oss:120b", "message": {"content": '{"links": []}', "thinking": "hmm"}, "done_reason": "stop", "prompt_eval_count": 5, "eval_count": 7}


class Reply:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return json.dumps(self.payload).encode()


def sent_to(monkeypatch, payload=ANSWER):
    seen = {}

    def urlopen(req, timeout=None):
        seen.update(url=req.full_url, headers=dict(req.header_items()), body=json.loads(req.data), timeout=timeout)
        return Reply(payload)

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    return seen


def test_a_request_carries_the_schema_and_the_answer_comes_back(monkeypatch):
    seen = sent_to(monkeypatch)
    response = OllamaCloudClient("gpt-oss:120b-cloud", think="medium", api_key="k", timeout_s=9).complete(REQUEST)
    assert seen["url"] == "https://ollama.com/api/chat" and seen["timeout"] == 9
    body = seen["body"]
    assert body["format"] == {"type": "object"} and body["think"] == "medium" and body["stream"] is False
    assert body["options"] == {"temperature": 0, "num_predict": 99}
    system, user = body["messages"]
    assert system["content"].startswith("Do the task.") and '{"type": "object"}' in system["content"]  # not enforced for every model
    assert user["content"] == "the record"
    assert seen["headers"]["Authorization"] == "Bearer k" and seen["headers"]["User-agent"] == "traceforge"
    assert (response.text, response.served_model, response.stop_reason) == ('{"links": []}', "gpt-oss:120b", "stop")
    assert response.usage == {"input_tokens": 5, "output_tokens": 7, "reasoning_chars": 3}  # the thinking text's length


FENCED = {**ANSWER, "message": {"content": '```json\n{"reason": "look", "tool": "overview"}\n```'}}


def test_a_reply_wrapped_in_a_code_fence_is_unwrapped_and_the_receipt_says_so(monkeypatch):
    # gemma4:31b sends its JSON inside ```json ... ``` even with the format set (seen 2026-11-23)
    sent_to(monkeypatch, FENCED)
    response = OllamaCloudClient("gemma4:31b-cloud", think=True, api_key="k").complete(REQUEST)
    assert response.text == '{"reason": "look", "tool": "overview"}'
    assert response.stop_reason == "stop:fence-stripped" and response.usage["reasoning_chars"] == 0


@pytest.mark.parametrize(
    "text",
    ['{"a": "```x```"}', 'note\n```json\n{"a": 1}\n```', '```json\n{"a": 1}\n``` and more', '{"a": 1}'],
)
def test_only_a_fence_around_the_whole_reply_is_removed(text):
    from traceforge.describe.llm import strip_fence

    assert strip_fence(text) == text


def test_the_agent_loop_reads_a_fenced_ollama_reply(monkeypatch):
    from traceforge.agent import FINISH, Tool, run_agent

    replies = iter([
        {"model": "g", "message": {"content": '```json\n{"reason": "look first", "tool": "peek", "argument": null, "final": null}\n```'}, "done_reason": "stop"},
        {"model": "g", "message": {"content": '```JSON\n{"reason": "done", "tool": "%s", "argument": null, "final": {"x": 1}}\n```' % FINISH}, "done_reason": "stop"},
    ])
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=None: Reply(next(replies)))
    run = run_agent(OllamaCloudClient("g", api_key="k"), "Do it.", "task", [Tool("peek", "look", lambda a: "seen")],
                    {"type": "object"}, lambda final, steps: [])
    assert run.status == "finished" and run.final == {"x": 1}
    assert [a.stop_reason for a in run.attempts] == ["stop:fence-stripped", "stop:fence-stripped"]


def test_think_is_left_out_unless_asked_for(monkeypatch):
    seen = sent_to(monkeypatch)
    OllamaCloudClient("m", api_key="k").complete(REQUEST)
    assert "think" not in seen["body"]


def test_no_key_and_errors_are_clear_and_the_key_stays_out_of_them(monkeypatch):
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    with pytest.raises(LLMError, match="set OLLAMA_API_KEY") as caught:
        OllamaCloudClient("m").complete(REQUEST)
    assert not caught.value.retryable

    def refused(code):
        def urlopen(req, timeout=None):
            raise urllib.error.HTTPError(req.full_url, code, "no", {}, io.BytesIO(b"nope"))

        return urlopen

    monkeypatch.setattr("urllib.request.urlopen", refused(429))
    with pytest.raises(LLMError) as caught:
        OllamaCloudClient("m", api_key="secret-key").complete(REQUEST)
    assert caught.value.retryable and "secret-key" not in str(caught.value)
    monkeypatch.setattr("urllib.request.urlopen", refused(403))
    with pytest.raises(LLMError) as caught:
        OllamaCloudClient("m", api_key="k").complete(REQUEST)
    assert not caught.value.retryable


def test_the_provider_plugs_in_like_the_others(monkeypatch):
    monkeypatch.setenv("OLLAMA_API_KEY", "k")
    client = make_client(DescribeOptions(provider="ollama", model="gpt-oss:120b-cloud", effort="high"))
    assert isinstance(client, OllamaCloudClient) and client.think == "high" and client.leaves_machine
    assert make_client(DescribeOptions(provider="ollama", model="m", thinking=False)).think is False
    with pytest.raises(ValueError, match="Ollama effort"):
        DescribeOptions(provider="ollama", model="m", effort="max")
    with pytest.raises(ValueError, match="Ollama effort"):
        LinkOptions(provider="ollama", model="m", effort="xhigh")
    assert LinkOptions(provider="ollama", model="m", thinking=True).label() == "ollama m (thinking)"
