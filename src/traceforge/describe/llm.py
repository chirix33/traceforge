"""The LLM boundary: one small interface, five implementations.

* ``ClaudeClient``      -- Claude through the official Anthropic SDK.
* ``OpenAIClient``      -- OpenAI's Responses API, as SimPhysQA's annotation stage used it.
* ``LocalServerClient`` -- an OpenAI-compatible chat-completions server
                           (vLLM, llama.cpp, Ollama), e.g. for the open models
                           SimPhysQA evaluated. Plain HTTP, no extra dependency.
* ``OllamaCloudClient`` -- models hosted by Ollama Cloud, through its own chat API.
* ``TemplateWriter``    -- not an LLM: writes descriptions from the projection
                           by fixed templates. An offline baseline and a way to
                           run the pipeline without a model.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlparse

from traceforge.describe.models import Projection

# Models that accept server-side refusal fallbacks (fallbacks="default").
FALLBACK_MODELS = {"claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


@dataclass
class LLMRequest:
    system: str
    user: str
    schema: dict
    max_tokens: int


@dataclass
class LLMResponse:
    text: str | None  # None when the provider declined
    served_model: str | None = None
    stop_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    request_id: str | None = None


class LLMError(RuntimeError):
    """The request could not be completed (credentials, network, provider error)."""

    def __init__(self, message: str, retryable: bool):
        self.retryable = retryable
        super().__init__(message)


class LLMClient(Protocol):
    provider: str
    model: str
    leaves_machine: bool  # True when the data is sent to another computer

    def complete(self, request: LLMRequest) -> LLMResponse: ...


# ---------------------------------------------------------------------------- Claude


class ClaudeClient:
    provider = "claude"
    leaves_machine = True

    def __init__(self, model: str, effort: str | None = None, refusal_fallbacks: bool = True, client: Any = None):
        import anthropic

        self._anthropic = anthropic
        self.model = model
        self.effort = effort
        self.fallbacks = refusal_fallbacks and model in FALLBACK_MODELS
        # Credentials: ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, or an `ant auth login` profile.
        self._client = client or anthropic.Anthropic()

    def complete(self, request: LLMRequest) -> LLMResponse:
        anthropic = self._anthropic
        output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": request.schema}}
        if self.effort:
            output_config["effort"] = self.effort
        kwargs = dict(
            model=self.model,
            max_tokens=request.max_tokens,
            system=request.system,
            messages=[{"role": "user", "content": request.user}],
            output_config=output_config,
        )
        try:
            if self.fallbacks:
                response = self._client.beta.messages.create(**kwargs, betas=[FALLBACK_BETA], fallbacks="default")
            else:
                response = self._client.messages.create(**kwargs)
        except anthropic.AuthenticationError as exc:
            raise LLMError("Claude rejected the credentials; set ANTHROPIC_API_KEY or run `ant auth login`", False) from exc
        except anthropic.PermissionDeniedError as exc:
            raise LLMError(f"Claude denied the request: {exc.message}", False) from exc
        except anthropic.NotFoundError as exc:
            raise LLMError(f"unknown model or endpoint: {exc.message}", False) from exc
        except anthropic.BadRequestError as exc:
            raise LLMError(f"Claude rejected the request: {exc.message}", False) from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("Claude rate limit reached after retries; try again later", True) from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Claude error {exc.status_code}: {exc.message}", exc.status_code >= 500) from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"could not reach Claude: {exc}", True) from exc

        usage = response.usage.model_dump(mode="json", exclude_none=True) if response.usage else {}
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            return LLMResponse(None, response.model, f"refusal:{category}" if category else "refusal", usage, response._request_id)
        text = next((b.text for b in response.content if b.type == "text"), None)
        return LLMResponse(text, response.model, response.stop_reason, usage, response._request_id)


# ---------------------------------------------------------------------------- OpenAI


class OpenAIClient:
    """OpenAI's Responses API with a strict JSON schema, as SimPhysQA's annotation stage
    calls it (simphysqa/annotation.py): no stored responses, no tools, no redirects."""

    provider = "openai"
    leaves_machine = True
    endpoint = "https://api.openai.com/v1/responses"
    max_response_bytes = 4_000_000

    def __init__(
        self,
        model: str,
        effort: str | None = "medium",
        api_key: str | None = None,
        timeout_s: float = 300.0,
        keep_first_json: bool = False,
    ):
        """``keep_first_json``: when a reply holds several output messages (gpt-5.6-sol sometimes
        sends two), keep the first if it is a JSON object, and say so in the stop reason
        (``completed:first-of-N``). Agents that take one step per reply turn it on."""
        import os

        self.model = model
        self.effort = effort
        self.timeout_s = timeout_s
        self.keep_first_json = keep_first_json
        self._key = api_key or os.environ.get("OPENAI_API_KEY")

    def complete(self, request: LLMRequest) -> LLMResponse:
        if not self._key:
            raise LLMError("no OpenAI key: set OPENAI_API_KEY (for example in .env)", False)
        body: dict[str, Any] = {
            "model": self.model,
            "store": False,
            "tools": [],
            "instructions": request.system,
            "input": request.user,
            "max_output_tokens": request.max_tokens,
            "text": {"format": {"type": "json_schema", "name": "trace_description", "strict": True, "schema": request.schema}},
        }
        if self.effort:
            body["reasoning"] = {"effort": self.effort}

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None

        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body).encode(),
            method="POST",
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.build_opener(NoRedirect).open(req, timeout=self.timeout_s) as resp:
                raw = resp.read(self.max_response_bytes + 1)
        except urllib.error.HTTPError as exc:
            detail = _error_message(exc.read().decode(errors="replace"))
            retryable = exc.code in (408, 409, 429) or exc.code >= 500
            if exc.code == 401:
                raise LLMError("OpenAI rejected the key (check OPENAI_API_KEY)", False) from exc
            raise LLMError(f"OpenAI error {exc.code}: {detail}", retryable) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise LLMError(f"could not reach OpenAI: {exc}", True) from exc
        if len(raw) > self.max_response_bytes:
            raise LLMError("OpenAI response exceeded the size limit", False)
        payload = json.loads(raw.decode())
        usage = payload.get("usage") or {}
        served, rid = payload.get("model"), payload.get("id")
        if payload.get("status") != "completed":
            reason = (payload.get("incomplete_details") or {}).get("reason", "unknown")
            stop = "max_tokens" if reason == "max_output_tokens" else f"incomplete:{reason}"
            return LLMResponse(_output_text(payload), served, stop, usage, rid)
        parts = [p for item in payload.get("output", []) if item.get("type") == "message" for p in item.get("content", [])]
        if any(p.get("type") == "refusal" for p in parts):
            return LLMResponse(None, served, "refusal", usage, rid)
        texts = [p["text"] for p in parts if p.get("type") == "output_text"]
        if self.keep_first_json and len(texts) > 1:
            try:
                first_is_object = isinstance(json.loads(texts[0]), dict)
            except ValueError:
                first_is_object = False
            if first_is_object:
                return LLMResponse(texts[0], served, f"completed:first-of-{len(texts)}", usage, rid)
        if len(texts) != 1:
            shape = ",".join(str(item.get("type")) + (f"/{item['phase']}" if item.get("phase") else "") for item in payload.get("output", []))
            return LLMResponse(None, served, f"no-single-output-text:{len(texts)} texts in [{shape}]", usage, rid)
        return LLMResponse(texts[0], served, "completed", usage, rid)


def _output_text(payload: dict) -> str | None:
    texts = [
        p.get("text")
        for item in payload.get("output", [])
        if item.get("type") == "message"
        for p in item.get("content", [])
        if p.get("type") == "output_text"
    ]
    return texts[0] if len(texts) == 1 else None


def _error_message(body: str) -> str:
    try:
        return json.loads(body)["error"]["message"][:300]
    except (ValueError, KeyError, TypeError):
        return body[:300]


# ---------------------------------------------------------------------------- local servers


class LocalServerClient:
    """An OpenAI-compatible ``/v1/chat/completions`` endpoint with JSON-schema output."""

    provider = "local"

    def __init__(
        self, model: str, base_url: str = "http://localhost:8000", timeout_s: float = 600.0, thinking: bool | None = None
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.thinking = thinking
        self.leaves_machine = (urlparse(self.base_url).hostname or "") not in LOCAL_HOSTS

    def complete(self, request: LLMRequest) -> LLMResponse:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": request.system}, {"role": "user", "content": request.user}],
            "max_tokens": request.max_tokens,
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "trace_description", "strict": True, "schema": request.schema},
            },
        }
        if self.thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": self.thinking}
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            raise LLMError(f"local server error {exc.code}: {detail}", exc.code >= 500) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise LLMError(f"could not reach the local server at {self.base_url}: {exc}", True) from exc
        try:
            choice = payload["choices"][0]
            message = choice["message"]
            text = message.get("content")
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected response from the local server: {str(payload)[:300]}", False) from exc
        usage = dict(payload.get("usage") or {})
        # evidence that the reasoning phase ran: vLLM's reasoning parser returns it apart from the content
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        usage["reasoning_chars"] = len(reasoning) if isinstance(reasoning, str) else 0
        return LLMResponse(text, payload.get("model"), choice.get("finish_reason"), usage, payload.get("id"))


class OllamaCloudClient:
    """Ollama Cloud's chat API. It does not enforce the output format for every model, so the
    schema is also written into the system message; the checks that follow every LLM call are
    what hold the output to it. A model's ``think`` is a level for some, on/off for others."""

    provider = "ollama"
    leaves_machine = True
    endpoint = "https://ollama.com/api/chat"

    def __init__(self, model: str, think: str | bool | None = None, api_key: str | None = None, timeout_s: float = 600.0):
        import os

        self.model = model
        self.think = think
        self.timeout_s = timeout_s
        self._key = api_key or os.environ.get("OLLAMA_API_KEY")

    def complete(self, request: LLMRequest) -> LLMResponse:
        if not self._key:
            raise LLMError("no Ollama key: set OLLAMA_API_KEY (for example in .env)", False)
        system = f"{request.system}\n\nReply with only a JSON object that follows this JSON schema:\n{json.dumps(request.schema)}"
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": request.user}],
            "format": request.schema,
            "stream": False,
            "options": {"temperature": 0, "num_predict": request.max_tokens},
        }
        if self.think is not None:
            body["think"] = self.think
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body).encode(),
            # The service's firewall refuses Python's default client name.
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json", "User-Agent": "traceforge"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            raise LLMError(f"Ollama error {exc.code}: {detail}", exc.code == 429 or exc.code >= 500) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise LLMError(f"could not reach Ollama: {exc}", True) from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("message"), dict):
            raise LLMError(f"unexpected response from Ollama: {str(payload)[:300]}", False)
        message = payload["message"]
        thinking = message.get("thinking")
        usage = {
            "input_tokens": payload.get("prompt_eval_count"),
            "output_tokens": payload.get("eval_count"),
            # evidence that the reasoning phase ran: the length of the thinking text the service returned
            "reasoning_chars": len(thinking) if isinstance(thinking, str) else 0,
        }
        text, stop = message.get("content") or None, payload.get("done_reason")
        if text is not None:
            unwrapped = strip_fence(text)
            if unwrapped != text:  # some models wrap the JSON in a Markdown code fence; the receipt says so
                text, stop = unwrapped, f"{stop}:fence-stripped"
        return LLMResponse(text, payload.get("model"), stop, usage)


_FENCE = re.compile(r"\A\s*```[A-Za-z]*[ \t]*\r?\n(.*?)\r?\n?[ \t]*```\s*\Z", re.S)


def strip_fence(text: str) -> str:
    """The reply without one Markdown code fence that wraps all of it (```json ... ```), else unchanged.
    Only a fence around the whole reply is removed, so nothing inside the reply is ever altered."""
    m = _FENCE.match(text)
    return m.group(1) if m else text


# ---------------------------------------------------------------------------- template baseline


class TemplateWriter:
    """Writes each sentence from the projection by fixed templates (no model involved)."""

    provider = "template"
    model = "template-v1"
    leaves_machine = False

    def __init__(self, sentence_limit: int = 140, summary_limit: int = 250):
        self.sentence_limit = sentence_limit
        self.summary_limit = summary_limit

    def complete(self, request: LLMRequest) -> LLMResponse:
        start = time.perf_counter()
        p = Projection.model_validate({"version": "-", **json.loads(request.user)})
        writer = self._ordinal if p.time_model == "ordinal" else self._timed
        summary, units = writer(p)
        text = json.dumps({"summary": summary, "units": units})
        return LLMResponse(text, self.model, "end_turn", {"seconds": round(time.perf_counter() - start, 4)})

    def _timed(self, p: Projection):
        unit = f" {p.time_unit}" if p.time_unit else ""
        units = []
        for u in p.units:
            parts = []
            for key in u.required[1:]:
                f = p.facts[key]
                frame = f" ({f.frame})" if f.frame and f.frame != "not_applicable" else ""
                parts.append(f"{f.entity} {f.quantity} is {_fmt(f.value)}{' ' + f.unit if f.unit and f.unit != '1' else ''}{frame}")
            text = f"At {_fmt(u.position)}{unit}, " + "; ".join(parts) + "." if parts else f"Step at {_fmt(u.position)}{unit}."
            units.append({"unit_id": u.unit_id, "text": text, "bindings": u.required})
        first, last = p.units[0], p.units[-1]
        names = ", ".join(f"{f.entity} {f.quantity}" for f in p.focus)
        text = f"Observed from {_fmt(first.position)} to {_fmt(last.position)}{unit}: {names}."
        return {"text": text, "bindings": p.summary_required}, units

    def _ordinal(self, p: Projection):
        units = []
        for u in p.units:
            events = [p.facts[k] for k in u.required]
            relations = [p.facts[k] for k in u.keys if p.facts[k].kind == "relation"]
            before = [r for r in relations if r.relation == "before"]
            together = [r for r in relations if r.relation in ("overlap", "concurrent")]
            mine = {f.key for f in events}
            for label in (lambda f: f.name or f.event_type, lambda f: f.event_type):
                names = " and ".join(label(f) for f in events)
                text = names + (" occurs" if len(events) == 1 else " occur")
                if before:
                    sources = sorted({label(p.facts[f"event:{r.source}"]) for r in before if f"event:{r.source}" in p.facts})
                    text = f"After {', '.join(sources)}, {text}"
                partners = sorted(
                    {label(p.facts[k]) for r in together for k in (f"event:{r.source}", f"event:{r.target}") if k in p.facts and k not in mine}
                )
                if partners:
                    text += f" together with {', '.join(partners)}"
                elif together:
                    text += " together"
                text += "."
                if len(text) <= self.sentence_limit:
                    break
            bindings = [*u.required, *[r.key for r in before + together]]
            for r in before + together:
                for k in (f"event:{r.source}", f"event:{r.target}"):
                    if k in p.facts and k not in bindings:
                        bindings.append(k)
            units.append({"unit_id": u.unit_id, "text": text, "bindings": bindings})
        first, last = p.units[0], p.units[-1]
        for label in (lambda f: f.name or f.event_type, lambda f: f.event_type):
            a = " and ".join(label(p.facts[k]) for k in first.required)
            b = " and ".join(label(p.facts[k]) for k in last.required)
            text = f"The recorded sequence runs from {a} to {b}."
            if len(text) <= self.summary_limit:
                break
        return {"text": text, "bindings": p.summary_required}, units


def _fmt(value) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(_fmt(v) for v in value) + "]"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)
