"""Stage 4 records: what the LLM is shown, what it must return, and the receipts."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from traceforge.trace.model import Value

# 0.2.0: digits inside names are not checked as numbers; text readings are stated as written; sets carry
# the code stamp and their spend, and a set is never continued by other code
DESCRIBE_VERSION = "0.2.0"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------- what the LLM sees


class Focus(_Strict):
    entity: str
    quantity: str


class ProjectedFact(_Strict):
    """One public fact, flattened for the prompt. ``key`` is the binding a sentence cites."""

    key: str
    kind: Literal["step", "observation", "event", "relation"]
    time: float | None = None  # steps: position; observations: their step's position
    entity: str | None = None
    quantity: str | None = None
    value: Value | None = None
    unit: str | None = None
    frame: str | None = None
    event_type: str | None = None
    name: str | None = None  # readable vocabulary name
    role: str | None = None
    scheduled: bool | None = None
    start: float | None = None
    end: float | None = None
    relation: str | None = None
    source: str | None = None  # relation endpoints (event ids)
    target: str | None = None


class ProjectedUnit(_Strict):
    """One thing to describe in one sentence: a time step, or a group of co-occurring events."""

    unit_id: str
    position: float
    keys: list[str]  # facts that belong to this unit
    required: list[str]  # facts its sentence must cite


class Projection(_Strict):
    version: str = DESCRIBE_VERSION
    episode_id: str
    time_model: str
    time_unit: str | None
    context: dict[str, str]
    entities: list[dict[str, str]]
    focus: list[Focus]
    context_keys: list[str]  # facts every sentence may cite (static, scheduled, unordered)
    summary_required: list[str]
    units: list[ProjectedUnit]
    facts: dict[str, ProjectedFact]


# ---------------------------------------------------------------------------- what the LLM returns


class Sentence(_Strict):
    text: str
    bindings: list[str]


class UnitSentence(Sentence):
    unit_id: str


class DescriptionOutput(_Strict):
    summary: Sentence
    units: list[UnitSentence]


# ---------------------------------------------------------------------------- options and receipts


CLAUDE_EFFORTS = {"low", "medium", "high", "xhigh", "max"}
OLLAMA_EFFORTS = {"low", "medium", "high"}


class DescribeOptions(_Strict):
    provider: Literal["claude", "openai", "ollama", "local", "template"]
    model: str
    base_url: str | None = None  # local servers
    effort: str | None = None  # Claude: low..max; OpenAI: its reasoning effort levels; ignored otherwise
    refusal_fallbacks: bool = True  # Claude server-side fallbacks on a policy decline
    # Local servers: False asks the chat template to skip its reasoning phase (the
    # ``enable_thinking`` switch reasoning-model templates read); None keeps the server default.
    # Ollama Cloud: the model's own on/off switch; ``effort`` sets a level where it has levels.
    thinking: bool | None = None
    timeout_s: float = Field(default=600.0, gt=0)  # per request; does not change what is written
    max_tokens: int = 16000
    max_focus: int = Field(default=1, ge=1, le=6)
    focus: list[Focus] | None = None  # overrides the episode's hint and the automatic choice
    summary_limit: int = 250
    sentence_limit: int = 140
    limit: int | None = Field(default=None, ge=1)  # describe at most this many episodes per call
    # stop before the set's recorded spend passes this many USD (the episode under way is redone later);
    # like ``limit`` it does not change what is written, so it is not part of the set id
    cost_cap_usd: float | None = Field(default=None, gt=0)
    prices: dict[str, float] | None = None  # input / cached_input / output per million, for a model with no recorded price

    @model_validator(mode="after")
    def _effort_fits_provider(self) -> DescribeOptions:
        if self.provider == "claude" and self.effort is not None and self.effort not in CLAUDE_EFFORTS:
            raise ValueError(f"Claude effort must be one of {sorted(CLAUDE_EFFORTS)}")
        if self.provider == "ollama" and self.effort is not None and self.effort not in OLLAMA_EFFORTS:
            raise ValueError(f"Ollama effort must be one of {sorted(OLLAMA_EFFORTS)}")
        if self.thinking is not None and self.provider not in ("local", "ollama"):
            raise ValueError("the thinking switch applies to local servers and Ollama only")
        return self

    def set_id(self, prompt_version: str) -> str:
        """Stable id of the description set these settings produce (``limit``, ``timeout_s`` and the cost
        cap and prices excluded: they decide when to stop, not what is written)."""
        settings = self.model_dump(mode="json", exclude={"limit", "timeout_s", "cost_cap_usd", "prices"})
        if settings["thinking"] is None:  # absent before the switch existed; keeps earlier set ids
            del settings["thinking"]
        body = json.dumps({"prompt": prompt_version, **settings}, sort_keys=True)
        return "desc-" + hashlib.sha256(body.encode()).hexdigest()[:12]

    def label(self) -> str:
        extra = self.effort or {True: "thinking", False: "no thinking", None: None}[self.thinking]
        return f"{self.provider} {self.model}" + (f" ({extra})" if extra else "")


class Attempt(_Strict):
    number: int  # 1 = first request, 2 = the one repair
    request_sha256: str
    response_text: str | None
    served_model: str | None = None
    stop_reason: str | None = None
    usage: dict[str, Any] = Field(default_factory=dict)
    request_id: str | None = None
    latency_s: float
    finding: str | None  # why it was rejected; None when accepted (transport errors interrupt the run instead)


class EpisodeDescription(_Strict):
    episode_id: str
    status: Literal["accepted", "rejected", "skipped"]  # skipped: nothing public to describe
    repaired: bool
    output: DescriptionOutput | None
    projection_digest: str
    attempts: list[Attempt]


class DescriptionSet(_Strict):
    version: str = DESCRIBE_VERSION
    code: str | None = None  # the TraceForge version and code fingerprint that made it (None: before 1.0.0)
    prompt_version: str
    schema_sha256: str
    options: DescribeOptions
    freeze_seal: str
    # One entry per call that sent data off this machine: who agreed, when, to where.
    consent: list[dict[str, Any]] = Field(default_factory=list)
    started_at: datetime
    episodes: dict[str, EpisodeDescription] = Field(default_factory=dict)
    usd: float | None = None  # what the set's requests cost at recorded prices (None: no price known)
