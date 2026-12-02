"""Gate 3 records: a sample of an item set, the packet a reviewer judges, and the judgments.

A review covers one item set. Up to ``per_family`` items of each family are
drawn (one per host episode, seeded), and the packet shows each with
everything needed to judge it: the public part a model sees, the private
reference, the facts both rest on with the source evidence they point to,
and the annotation shown with the question. For every context episode with
text it also shows the whole text, where the public part ends and the facts
each sentence is tied to, so the reviewer can check the cut and the evidence
links. The packet therefore holds private answers and goes only to the reviewer.

Which LLM wrote the annotation is not in the packet (SimPhysQA keeps the
provider in an organiser-only key), so a reviewer cannot favour one model.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from enum import StrEnum
from fractions import Fraction
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from traceforge.capability.contracts import Family
from traceforge.freeze.models import Cutoff
from traceforge.items.models import Item
from traceforge.language.models import ComposedEpisode

# 0.3.0: census reviews; the full text of each context episode, to check its cut
# 0.4.0: evidence names the source's own files; an optional worked example
REVIEW_VERSION = "traceforge-review/0.4.0"
# G3: a family with a larger share of material errors in its sample fails review.
MATERIAL_ERROR_LIMIT = Fraction(1, 5)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Route(StrEnum):
    DESIGNATED = "designated-reviewer"  # the packet is sent to a named reviewer, who submits with a token
    SELF_ATTESTED = "self-attested"  # decided in the app by someone standing in for an expert


ATTESTATION = "I am taking this decision in place of an expert."

Judgement = Literal["acceptable", "material_error"]
Finding = Literal["acceptable", "material_error", "not_applicable"]
Criterion = Literal["reference", "language_fidelity", "qa_validity", "evidence_sufficiency", "public_private_separation"]
ErrorCategory = Literal[
    "reference_error",
    "unit_frame_error",
    "language_error",
    "ambiguous_question",
    "unsupported_claim",
    "insufficient_evidence",
    "future_leakage",
    "missing_annotation",
    "mapping_error",
    "other",
]
MAPPING_ERROR = "mapping_error"


class ReviewOptions(_Strict):
    # G3 default: about 10 items per family. Which items is not an option: the sample is
    # seeded by the item set's digest (``packet.draw_sample``), so no one can choose it.
    per_family: int = Field(default=10, ge=1, le=200)
    # Every item instead of a sample (a small item set, or a full walk-through of one record):
    # nothing is chosen either way. ``per_family`` does not apply.
    census: bool = False


class FamilySample(_Strict):
    family: Family
    population: int  # items of the family in the item set
    episodes: int  # host episodes with an item of the family
    sampled: list[str]  # item ids, in review order


class ReviewRequest(_Strict):
    """What was sent for review, to whom, and how a submission is checked."""

    version: str = REVIEW_VERSION
    code: str | None = None  # the TraceForge version and code fingerprint that made the request (None: before 1.0.0)
    review_id: str
    item_set_id: str
    item_set_digest: str
    description_set: str | None  # kept out of the packet
    options: ReviewOptions
    worked_example: str | None = None  # the worked example the packet shows; it is guidance, never a judgment
    samples: list[FamilySample]
    route: Route
    reviewer: str  # designated: the address the packet goes to; self-attested: who will decide
    requested_by: str
    requested_at: datetime
    expires_at: datetime | None = None  # designated only
    token_sha256: str | None = None  # designated only; the token itself is never stored
    resume_state: str  # the run state to return to once the review is closed
    rubric_version: str
    packet_digest: str

    def sampled_ids(self) -> list[str]:
        return [i for s in self.samples for i in s.sampled]


class Excerpt(_Strict):
    """What one evidence pointer of a fact points at in the source."""

    kind: Literal["text_span", "json_pointer", "table_cell"]
    pointer: str  # where it is, in the source's own files: file, sheet, row, sentence
    internal: str  # TraceForge's own name for the same place
    derived: bool = False  # placed by TraceForge's evidence linking, so the reviewer audits it too
    text: str  # the span (with a little context), value or cell, shortened if long


class PacketFact(_Strict):
    ref: str  # episode#key
    name: str = ""  # readable: an event's name, a relation as "A before B", a reading as "quantity of entity"
    roles: list[str]  # answer, binding, disclosed, supplied, claim
    # public: in the public view; disclosed: private, but named or supplied by the question on
    # purpose (a predictive query time, an explanation's readings); private: never shown
    visibility: Literal["public", "disclosed", "private"]
    provenance: str | None
    content: dict[str, Any]  # the fact without its pointers
    evidence: list[Excerpt]


class SentenceFact(_Strict):
    key: str  # the fact's key in its episode
    name: str  # an event's readable name; otherwise the key
    held_back: bool  # the cutoff holds it back
    linked: bool  # tied to this sentence only by TraceForge's evidence links, which need checking


class AuditSentence(_Strict):
    n: int
    text: str
    shown: Literal["yes", "partly", "no"]  # in the public text; partly: the cut falls inside it
    facts: list[SentenceFact]  # facts whose evidence points into this sentence


class TextAudit(_Strict):
    """One source text of an episode in full, sentence by sentence, with where its public part
    ends and the facts each sentence is tied to: what a reviewer needs to check the cut (no
    public sentence may show a held-back fact) and the links TraceForge placed."""

    source_id: str
    file: str | None = None  # the file the text was read from
    shown: Literal["full", "truncated", "withheld"]
    sentences: list[AuditSentence]


class PacketEpisode(_Strict):
    """A context episode as the model sees it, and where its public part ends."""

    episode_id: str
    cutoff: Cutoff
    annotation: ComposedEpisode
    episode: dict[str, Any]  # the public view
    texts: dict[str, str]  # public text of each source
    held_back: list[SentenceFact] = Field(default_factory=list)  # every fact the cutoff holds back
    text_audit: list[TextAudit] = Field(default_factory=list)


class PacketItem(_Strict):
    position: int
    item: Item  # public part, private reference and quality
    facts: list[PacketFact]
    context: list[PacketEpisode]


class ExampleStep(_Strict):
    number: int
    reason: str
    tool: str
    argument: str | None = None
    saw: str  # what the tool returned, shortened if long


class ExampleFinding(_Strict):
    criterion: str
    finding: str
    why: str
    quotes: list[str]


class ExampleFormField(_Strict):
    field: str
    value: str
    why: str


class ExampleView(_Strict):
    """A worked example as a reviewer sees it: guidance by an AI assistant, never counted. The
    provider and model are not here, so a reviewer cannot tell them from the annotating model."""

    item_id: str
    approach: str
    steps: list[ExampleStep]
    criteria: list[ExampleFinding]
    judgment: str
    categories: list[str]
    note: str | None = None
    filling_the_form: list[ExampleFormField]


class ReviewPacket(_Strict):
    version: str = REVIEW_VERSION
    rubric_version: str
    review_id: str
    items: list[PacketItem]
    usage_notes: list[str]
    worked_example: ExampleView | None = None
    no_example: str | None = None  # why this packet cannot have a worked example, when it cannot

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()


class Judgment(_Strict):
    """One reviewer's verdict on one item (SimPhysQA's rating form, without the reviewer id)."""

    item_id: str
    judgment: Judgement
    criteria: dict[Criterion, Finding] = Field(default_factory=dict)  # optional per-criterion findings
    categories: list[ErrorCategory] = Field(default_factory=list)
    note: str | None = None


class FamilyResult(_Strict):
    family: Family
    population: int
    sampled: int
    material_errors: int
    error_rate: float
    # passed: packaged without the items judged material errors; regenerate: not packaged from
    # this item set, but may be built again (another LLM, or after a repair) and reviewed once
    # more; demoted: failed after its one regeneration, so not packaged from this item set and
    # demoted in any later review of this attempt
    outcome: Literal["passed", "regenerate", "demoted"]
    dropped: list[str]  # items judged material errors; never packaged
    reason: str
