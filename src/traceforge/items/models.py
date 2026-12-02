"""Stage 6 records: QA items of the approved families, each with a public and a private part.

An item never copies an episode's data. Its public part is a question, how the
answer is to be given, and pointers (``FactRef``) to the public facts it rests
on; the episodes it is asked about are named in ``context_episode_ids`` and are
shown through their frozen public views and annotation. Its private part is the
reference answer and the facts it is read from. Packaging joins the two.

Pointers into private facts appear in the public part only as ``disclosed``:
a query time named by a predictive question, or a reading an explanation
supplies on purpose. Nothing else private may be named in public, and no item
may show what another item holds back as its answer. What a clarification
question leaves out is part of the reference, so it is private.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from traceforge.capability.contracts import Family
from traceforge.capability.report import Status
from traceforge.trace.model import Value

# 0.4.0: "next-events" names the shown events and states its rule in steps; its reference lists
# what is held back and why each held-back event is or is not next (Gate 3 review of 2026-11-23)
# 0.5.0: readings that a series holds twice with different values at one step are never asked about; a
# matched comparison counts the readings compared strictly before the intervention ("Before the
# intervention starts, ...")
ITEMS_VERSION = "traceforge-items/0.5.0"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


AnswerValue = Value | list[str] | None


class FactRef(_Strict):
    """One fact of one episode, by its freeze key (step:, observation:, event:, relation:, outcome:)."""

    episode_id: str
    key: str

    def __str__(self) -> str:
        return f"{self.episode_id}#{self.key}"


class Tolerance(_Strict):
    """How far an answer may be from the reference and still count (radius = absolute + relative x |reference|)."""

    metric: Literal["exact", "absolute", "euclidean", "rotation_angle"]
    absolute: float = 0.0
    relative: float = 0.0


class AnswerSpec(_Strict):
    answer_type: Literal["number", "vector", "boolean", "category", "set", "claims"]
    unit: str | None = None
    frame: str | None = None
    options: list[str] | None = None  # the closed set a category answer is chosen from
    tolerance: Tolerance | None = None  # None: not scored numerically (sets, claims) or no tolerance declared
    # exact-readout: copied from the record, so no tolerance; source: the dataset declares it;
    # undeclared: the dataset gives none, so only exact answers match the reference
    tolerance_origin: Literal["exact-readout", "source", "undeclared"] | None = None
    rule: str  # how the reference answer is read and compared


class Disclosure(_Strict):
    fact: FactRef
    reason: str


class Supplied(_Strict):
    """A reading handed to the model with the question (explanation comparisons)."""

    condition: str
    fact: FactRef
    time: float | None = None
    entity: str | None = None
    quantity: str | None = None
    value: Value
    unit: str | None = None
    frame: str | None = None


class ClarificationPrompt(_Strict):
    """What the model is told: to ask before answering. Never which selector is missing --
    finding that out is what the item tests (SimPhysQA's stage-1 behaviour)."""

    instruction: str


class Withheld(_Strict):
    """The selector a clarification question leaves out, and the reference clarifying question."""

    selector: Literal["entity", "time", "episode"]
    options: list[str] | None = None  # the visible candidates, when they are finite
    reference_question: str  # authored, never a model turn
    acceptable: str  # what counts as an equivalent question


class PublicPart(_Strict):
    question: str
    context_episode_ids: list[str]
    answer_spec: AnswerSpec
    bindings: list[FactRef] = Field(default_factory=list)  # public facts the question rests on
    disclosed: list[Disclosure] = Field(default_factory=list)
    supplied: list[Supplied] = Field(default_factory=list)
    clarification: ClarificationPrompt | None = None


class ReferenceClaim(_Strict):
    kind: str
    text: str
    bindings: list[FactRef]


class Completion(_Strict):
    """One way to fill a clarification question's missing selector, with the answer it then has."""

    value: str | float
    reply: str  # the recorded reply supplying only the selector; authored, never a model turn
    resolved_question: str
    answer: AnswerValue
    answer_text: str
    answer_facts: list[FactRef]


class Certificate(_Strict):
    """Why two completions have answers no single response can match under the scorer."""

    witnesses: list[int]  # indices into completions
    metric: str
    separation: float | None = None
    radii: list[float] | None = None
    tolerance_origin: Literal["source", "undeclared"] | None = None
    statement: str


class PrivatePart(_Strict):
    answer: AnswerValue = None  # None for explanation (claims) and clarification (see completions)
    answer_text: str
    answer_facts: list[FactRef] = Field(default_factory=list)
    claims: list[ReferenceClaim] = Field(default_factory=list)
    withheld: Withheld | None = None  # clarification only
    completions: list[Completion] = Field(default_factory=list)
    resolved: int | None = None  # the completion the recorded reply picks
    certificate: Certificate | None = None
    derivation: dict[str, Any] = Field(default_factory=dict)  # what determined the item, for audit


class ItemQuality(_Strict):
    """What a reader must know about how far the item's answer can be trusted."""

    family_status: Status  # as approved at Gate 2
    weaknesses: list[str]  # quality requirements this episode fails (accepted at Gate 2)
    caveats: list[str]  # the evidence check's caveats for this episode
    # source: every answer fact points into the source; linked: some do only through TraceForge's evidence
    # links (derived, to be audited); labels-only: some point nowhere into it
    answer_evidence: Literal["source", "linked", "labels-only"]
    derived_facts: int  # answer facts TraceForge derived; need expert audit
    notes: list[str] = Field(default_factory=list)  # limits of this particular item


class Item(_Strict):
    item_id: str
    family: Family
    kind: str  # the builder rule that made it
    episode_id: str  # the host episode; the item inherits its split
    split: str
    public: PublicPart
    private: PrivatePart
    quality: ItemQuality

    @staticmethod
    def make_id(family: Family, kind: str, identity: Any) -> str:
        body = json.dumps([ITEMS_VERSION, family.value, kind, identity], sort_keys=True, default=str)
        return f"{family.value}-{hashlib.sha256(body.encode()).hexdigest()[:16]}"


class Skip(_Strict):
    """An approved episode that yielded no item of a family, and why."""

    family: Family
    episode_id: str
    reason: str


class ItemOptions(_Strict):
    max_per_episode: int = Field(default=1, ge=1, le=50)  # items per family per episode, first candidates first

    def set_id(self, description_set: str | None) -> str:
        body = json.dumps([ITEMS_VERSION, description_set, self.model_dump(mode="json")], sort_keys=True)
        return f"items-{hashlib.sha256(body.encode()).hexdigest()[:12]}"


class ItemSet(_Strict):
    version: str = ITEMS_VERSION
    freeze_seal: str
    language_digest: str
    description_set: str | None  # whose accepted sentences annotate the items' episodes; None: event language only
    options: ItemOptions
    items: list[Item]
    skipped: list[Skip]

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()

    def counts(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for item in self.items:
            row = out.setdefault(item.family.value, {"items": 0, "episodes": 0, "skipped": 0})
            row["items"] += 1
        for family in {i.family for i in self.items}:
            out[family.value]["episodes"] = len({i.episode_id for i in self.items if i.family is family})
        for s in self.skipped:
            out.setdefault(s.family.value, {"items": 0, "episodes": 0, "skipped": 0})["skipped"] += 1
        return out
