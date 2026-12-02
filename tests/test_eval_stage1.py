"""A smoke test of scripts/eval_stage1.py with a fake model: no network, no spend."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from traceforge import code_sha256
from traceforge.describe.llm import LLMResponse

ROOT = Path(__file__).resolve().parents[1]
SYNTH = ROOT / "tests" / "fixtures" / "synth"


@pytest.fixture
def ev():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("eval_stage1_under_test", ROOT / "scripts" / "eval_stage1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeAgent:
    """Answers the first request with the bundle's own plan, as a finished reply."""

    def __init__(self, provider, model, plan):
        self.provider, self.model, self.leaves_machine = provider, model, provider != "local"
        self.plan = plan
        self.systems = []

    def complete(self, request):
        self.systems.append(request.system)
        reply = {"reason": "the plan reads the series", "tool": "finish", "argument": None,
                 "final": {"summary": "one record per episode; a list of readings", "context_use": None}, "plan": self.plan}
        usage = {"input_tokens": 1000, "output_tokens": 100, "reasoning_chars": 42 if self.provider == "ollama" else 0}
        return LLMResponse(json.dumps(reply), self.model, "completed", usage)


@pytest.fixture
def fake(monkeypatch):
    plan = json.loads((SYNTH / "no-events" / "reading_plan.json").read_text(encoding="utf-8"))
    made = []

    def make(options):
        agent = FakeAgent(options.provider, options.model, plan)
        made.append((options, agent))
        return agent

    monkeypatch.setattr("traceforge.ingest.agent.make_reading_client", make)
    return made


def run(ev, out, *extra):
    return ev.main(["run", "--out", str(out), "--bundles-dir", str(SYNTH), "--bundles", "no-events", "--tier", "shapes", *extra])


def test_runs_are_named_by_llm_tier_and_prompt_and_scored_with_their_versions(ev, fake, tmp_path, capsys):
    out = tmp_path / "eval"
    assert run(ev, out, "--llm", "openai", "--repeats", "1") == 0
    f = out / "blind" / "no-events" / "openai-shapes-original-r1.json"
    receipt = json.loads(f.read_text(encoding="utf-8"))
    assert receipt["status"] == "finished" and receipt["prompt_variant"] == "original"
    assert receipt["code_sha256"] == code_sha256() and receipt["traceforge_version"] == "1.0.0" and receipt["reader_version"]
    assert receipt["consent"][0]["by"] == ev.OPENAI_CONSENT
    score = json.loads(f.with_suffix(".score.json").read_text(encoding="utf-8"))
    assert score["verdicts_match"] == 5 and score["versions"]["code_sha256"] == code_sha256() and score["versions"]["checker"] == "0.2.0"
    options, _ = fake[0]
    assert (options.provider, options.model, options.effort) == ("openai", "gpt-5.6-sol", "low")

    assert ev.main(["table", "--out", str(out)]) == 0
    table = capsys.readouterr().out
    assert "| openai | shapes | blind | original | 1 | 1 / 0 / 0 | 5/5 | 5/5 |" in table


def test_gemma_is_sent_with_the_ollama_consent_and_thinking_on_and_one_repeat(ev, fake, tmp_path):
    out = tmp_path / "eval"
    assert run(ev, out, "--llm", "gemma") == 0
    options, agent = fake[0]
    assert (options.provider, options.model, options.thinking) == ("ollama", "gemma4:31b-cloud", True)
    files = sorted(p.name for p in (out / "blind" / "no-events").glob("*-r*.json") if not p.name.endswith(".score.json"))
    assert files == ["gemma-shapes-original-r1.json"]  # one repeat by default
    receipt = json.loads((out / "blind" / "no-events" / files[0]).read_text(encoding="utf-8"))
    assert receipt["consent"][0]["by"] == ev.OLLAMA_CONSENT and receipt["usage"]["reasoning_chars"] == 42


def test_the_qwen_thinking_control_has_its_own_name(ev, fake, tmp_path):
    out = tmp_path / "eval"
    assert run(ev, out, "--llm", "qwenthink", "--tier", "local") == 0
    options, _ = fake[0]
    assert (options.provider, options.thinking) == ("local", True)
    assert (out / "blind" / "no-events" / "qwenthink-local-original-r1.json").exists()
    assert ev.parse_name("qwenthink-local-original-r1") == ("qwenthink", "local", "original", "r1")
    assert ev.parse_name("openai-shapes-r2") == ("openai", "shapes", "original", "r2")  # the 2026-11-21 names


def test_rewordings_run_only_once_approved_and_are_sent_as_written(ev, fake, tmp_path, monkeypatch):
    import stage1_prompt_variants as V

    assert V.STATUS == "approved"  # by the user in chat, 2026-11-23
    out = tmp_path / "eval"
    with monkeypatch.context() as m:  # drafts are refused unless explicitly allowed
        m.setattr(V, "STATUS", "draft")
        with pytest.raises(SystemExit, match="draft"):
            run(ev, out, "--llm", "openai", "--repeats", "1", "--variant", "r2")
    assert run(ev, out, "--llm", "openai", "--repeats", "1", "--variant", "r2") == 0  # approved: no flag needed
    receipt = json.loads((out / "blind" / "no-events" / "openai-shapes-r2-r1.json").read_text(encoding="utf-8"))
    assert receipt["prompt_variant"] == "r2"
    _, agent = fake[0]
    assert agent.systems[0].startswith(V.VARIANTS["r2"])
    from traceforge.ingest.agent import prompt_sha256

    assert receipt["prompt_sha256"] == prompt_sha256(V.VARIANTS["r2"]) != prompt_sha256()


def test_the_old_evaluation_and_folders_made_by_other_code_are_refused(ev, fake, tmp_path):
    with pytest.raises(SystemExit, match="earlier code"):
        run(ev, ROOT / "runs" / "stage1-eval", "--llm", "openai")
    out = tmp_path / "eval"
    assert run(ev, out, "--llm", "openai", "--repeats", "1") == 0
    f = out / "blind" / "no-events" / "openai-shapes-original-r1.json"
    receipt = json.loads(f.read_text(encoding="utf-8"))
    receipt["code_sha256"] = "0" * 64
    f.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(SystemExit, match="other TraceForge code"):
        run(ev, out, "--llm", "openai", "--repeats", "2")


def test_the_openai_budget_counts_only_this_evaluation(ev, fake, tmp_path, capsys):
    out = tmp_path / "eval"
    assert run(ev, out, "--llm", "openai", "--repeats", "1", "--budget-usd", "0.01") == 1
    assert "exceeds the budget left" in capsys.readouterr().out
