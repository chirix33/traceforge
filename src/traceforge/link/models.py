"""Evidence-linking records: which sentence of an episode's text shows which fact, and the receipts.

Narrative sources (reports, write-ups, notes) often state what the record's facts
say without being tied to them: an annotator's label says two events are
ordered, but not where the text shows it. Evidence linking places those ties.
Every link it makes is derived -- TraceForge's work, not the source's -- so it
reaches the facts as derived evidence pointers, which the evidence check
counts as needing expert audit, and Gate 3 shows to the reviewer.

The risk that matters is a fact that is linked but has a mention the links
miss: the freeze cuts text before the first linked mention, so a missed earlier
one stays public. Two fixed steps target it. Long texts are read in windows of
sentences, so no request is too long to read whole. A recall pass then asks,
for every event and outcome that has links, for the other sentences that refer
to it. Both only ever add links to facts that already have some, which can move
a cut earlier but never make a withheld text public.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from traceforge.describe.models import CLAUDE_EFFORTS, OLLAMA_EFFORTS, Attempt

LINK_VERSION = "traceforge-links/0.2.0"
WORD_MATCH = "word-match"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LinkOptions(_Strict):
    # word-match: no model; links each event to the sentences that name it (its id or vocabulary
    # name). Always run alongside a model too, since a missed mention is what could leak.
    provider: Literal["claude", "openai", "ollama", "local", "word-match"]
    model: str
    base_url: str | None = None  # local servers
    effort: str | None = None
    refusal_fallbacks: bool = True
    thinking: bool | None = None  # local servers and Ollama
    timeout_s: float = Field(default=600.0, gt=0)  # per request; does not change what is linked
    max_tokens: int = 16000
    # A text longer than this is read in windows of whole sentences, each overlapping the last by
    # ``overlap`` sentences (context for a sentence that refers back); its sentence numbers stay the same.
    # stop before the set's recorded spend passes this many USD; not part of the set id (see DescribeOptions)
    cost_cap_usd: float | None = Field(default=None, gt=0)
    prices: dict[str, float] | None = None
    window_chars: int = Field(default=20000, ge=200)
    overlap: int = Field(default=3, ge=0)
    recall: bool = True  # the second, recall pass over events and outcomes that have links
    limit: int | None = Field(default=None, ge=1)  # link at most this many episodes per call

    @model_validator(mode="after")
    def _fits_provider(self) -> LinkOptions:
        if self.provider == "claude" and self.effort is not None and self.effort not in CLAUDE_EFFORTS:
            raise ValueError(f"Claude effort must be one of {sorted(CLAUDE_EFFORTS)}")
        if self.provider == "ollama" and self.effort is not None and self.effort not in OLLAMA_EFFORTS:
            raise ValueError(f"Ollama effort must be one of {sorted(OLLAMA_EFFORTS)}")
        if self.thinking is not None and self.provider not in ("local", "ollama"):
            raise ValueError("the thinking switch applies to local servers and Ollama only")
        return self

    def set_id(self, prompt_version: str) -> str:
        """Stable id of the link set these settings produce (``limit``, ``timeout_s`` and the cost cap and
        prices excluded)."""
        settings = self.model_dump(mode="json", exclude={"limit", "timeout_s", "cost_cap_usd", "prices"})
        body = json.dumps({"prompt": prompt_version, "version": LINK_VERSION, **settings}, sort_keys=True)
        return "links-" + hashlib.sha256(body.encode()).hexdigest()[:12]

    def label(self) -> str:
        extra = self.effort or {True: "thinking", False: "no thinking", None: None}[self.thinking]
        return f"{self.provider} {self.model}" + (f" ({extra})" if extra else "")


class Link(_Strict):
    """One fact shown by one sentence of one text source."""

    fact: str  # the fact's key in its episode (event:, relation:, outcome:)
    source_id: str
    sentence: int  # 1-based, in the episode's sentence numbering
    start: int  # the sentence's characters in the source text, end exclusive
    end: int
    quote: str | None  # the model's verbatim words from the sentence; the matched name for word-match
    by: Literal["model", "recall", "word-match"]  # recall: found by the recall pass


class LinkRequest(_Strict):
    """One request to the model over one window of sentences, with its repair if it needed one."""

    step: Literal["link", "recall"]
    first: int  # the window's sentences, inclusive
    last: int
    readable: bool  # some output could be read (its invalid entries are in the episode's ``dropped``)
    attempts: list[Attempt]


class EpisodeLinks(_Strict):
    episode_id: str
    # accepted: the model's output was read for every window (invalid entries dropped, see ``dropped``);
    # rejected: some window had no usable output, so none of the model's links are kept, since links
    # from only part of the text would miss mentions (word-match links are still kept);
    # skipped: no text, or no fact without evidence
    status: Literal["accepted", "rejected", "skipped"]
    repaired: bool
    targets: int  # facts that had no evidence in the text
    linked: int  # of those, facts that now have at least one link
    links: list[Link]
    dropped: list[str] = Field(default_factory=list)  # why entries of the final outputs were refused
    input_digest: str  # the sentences and facts the model was given
    windows: int = 1  # how many windows the text was read in
    # done: every window was read; incomplete: some window was not (the links found stand);
    # not-run: switched off, no model, or no event or outcome with links
    recall: Literal["done", "incomplete", "not-run"] = "not-run"
    recall_targets: int = 0  # events and outcomes the recall pass looked for
    requests: list[LinkRequest] = Field(default_factory=list)

    @property
    def attempts(self) -> list[Attempt]:
        return [a for r in self.requests for a in r.attempts]


class LinkSet(_Strict):
    version: str = LINK_VERSION
    code: str | None = None  # the TraceForge version and code fingerprint that made it (None: before 1.0.0)
    prompt_version: str
    schema_sha256: str
    options: LinkOptions
    source_digest: str  # the data it was made for, read with these mapping edits
    mapping_digest: str
    consent: list[dict[str, Any]] = Field(default_factory=list)  # one entry per call that sent text off this machine
    usd: float | None = None  # what the set's requests cost at recorded prices (None: no price known)
    started_at: datetime
    episodes: dict[str, EpisodeLinks] = Field(default_factory=dict)

    def digest(self) -> str:
        """What was linked. Not part of it: the code stamp, the spend and the cost cap (how and when the
        set was made, not what it holds), so a set stored before they were recorded keeps its digest."""
        data = self.model_dump(mode="json", exclude={"code", "usd"})
        for k in ("cost_cap_usd", "prices"):
            data["options"].pop(k, None)
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    def counts(self) -> dict[str, int]:
        eps = list(self.episodes.values())
        out = {s: sum(e.status == s for e in eps) for s in ("accepted", "rejected", "skipped")}
        out["repaired"] = sum(e.repaired and e.status == "accepted" for e in eps)
        out["targets"] = sum(e.targets for e in eps)
        out["linked"] = sum(e.linked for e in eps)
        out["links"] = sum(len(e.links) for e in eps)
        out["by_model"] = sum(lk.by == "model" for e in eps for lk in e.links)
        out["by_recall"] = sum(lk.by == "recall" for e in eps for lk in e.links)
        out["by_word_match"] = sum(lk.by == "word-match" for e in eps for lk in e.links)
        out["dropped"] = sum(len(e.dropped) for e in eps)
        out["windowed"] = sum(e.windows > 1 for e in eps)
        out["recall_done"] = sum(e.recall == "done" for e in eps)
        out["recall_incomplete"] = sum(e.recall == "incomplete" for e in eps)
        return out
