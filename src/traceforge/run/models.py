"""Records for a pipeline run and its human gate decisions.

A run moves through these states (Part A):

    INGESTED --gate1 approve--> MAPPING_APPROVED --report--> REPORTED --gate2 approve--> FAMILIES_APPROVED --freeze--> FROZEN
    MAPPING_APPROVED / REPORTED --link (repeatable until every episode is done)--> MAPPING_APPROVED
       (evidence linking, G2: the completed link set is applied to the data from the report on;
        a run that had its report goes back to have it rebuilt)
    FROZEN --describe (repeatable until every episode is done)--> DESCRIBED
    (a run may be described several times, once per provider/model/settings: one description set each)
    FROZEN / DESCRIBED --language--> same state (deterministic event language)
    FROZEN / DESCRIBED --items--> same state (QA items: one item set per annotation and options)
    FROZEN / DESCRIBED --request-review--> AWAITING_REVIEW (Gate 3: a sample of one item set)
    AWAITING_REVIEW --gate3--> back to FROZEN / DESCRIBED, or NEEDS_REVISION on a mapping error
    AWAITING_REVIEW --withdraw-review--> back to FROZEN / DESCRIBED
    FROZEN / DESCRIBED / AWAITING_REVIEW --package--> same state (Stage 7: a final package of the
       families Gate 3 passed, or a draft of items not yet decided)
       |  gate1 revise                              |               |  gate2 revise
       +----------------> NEEDS_REVISION <-- data changed ----------+
                               |  resubmit (new data) -> INGESTED, next attempt
                               |  reopen (same data, to fix the mapping) -> INGESTED, next attempt
    any non-terminal state --cancel--> CANCELLED

While waiting for Gate 1 a run can also be edited (INGESTED --edit--> INGESTED):
the person corrects how the data was read, and the result is re-validated.

Every decision is bound to digests of what the decider saw: Gate 1 to the
"review digest" (the bundle's content digest together with the current mapping
edits), Gate 2 to the capability report's digest, Gate 3 to the review
packet's digest. A decision made against anything else is refused.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from traceforge.capability.contracts import Family
from traceforge.capability.report import Status
from traceforge.ingest.edits import MappingEdits
from traceforge.ingest.plan import ReadingPlan
from traceforge.package.models import PackageRecord
from traceforge.review.example import WorkedExampleRecord
from traceforge.review.models import FamilyResult, Judgment, Route
from traceforge.trace.model import Finding


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def review_digest(source_digest: str, mapping_digest: str) -> str:
    """Identity of what Gate 1 shows: this data, read with these edits."""
    return hashlib.sha256(f"{source_digest}\0{mapping_digest}".encode()).hexdigest()


def interpretation_digest(edits_digest: str, plan_digest: str | None) -> str:
    """Identity of how the data is read: the Gate 1 edits, plus the reading plan when there is one
    (Stage 1). Without a plan it is the edits' digest, so runs read by an adapter are unchanged."""
    if plan_digest is None:
        return edits_digest
    return hashlib.sha256(f"plan:{plan_digest}\0{edits_digest}".encode()).hexdigest()


class RunState(StrEnum):
    INGESTED = "ingested"  # waiting for Gate 1
    MAPPING_APPROVED = "mapping_approved"  # Gate 1 passed; the capability report can be built
    REPORTED = "reported"  # waiting for Gate 2
    FAMILIES_APPROVED = "families_approved"  # Gate 2 passed; Stage 3 may start
    FROZEN = "frozen"  # splits, cutoffs and the private seal are fixed; LLM stages may start
    DESCRIBED = "described"  # at least one description set covers every public view
    AWAITING_REVIEW = "awaiting_review"  # Gate 3: a review packet is out; waiting for the decision
    NEEDS_REVISION = "needs_revision"  # waiting for revised data
    CANCELLED = "cancelled"


class Action(StrEnum):
    APPROVE = "approve"
    REVISE = "revise"
    CANCEL = "cancel"


class RunEvent(_Strict):
    at: datetime
    attempt: int
    kind: str  # e.g. "ingested", "gate1:approve", "data-changed"
    actor: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)
    code: str | None = None  # the TraceForge version and code fingerprint that recorded it (``traceforge.code_stamp``)


class ReviewRecord(_Strict):
    """A Gate 3 review of the current attempt, as the run tracks it."""

    item_set: str
    item_set_digest: str  # the content reviewed: an item set rebuilt under the same id is new content
    route: Route
    status: Literal["open", "withdrawn", "decided"]
    outcome: str | None = None  # the decision's overall outcome
    families: dict[str, str] = Field(default_factory=dict)  # family -> passed / regenerate / demoted


class Run(_Strict):
    id: str
    created_at: datetime
    state: RunState
    attempt: int  # increases with every resubmission of revised data
    bundle_path: str
    source_digest: str  # content digest of the current attempt's bundle
    mapping_edits: MappingEdits = Field(default_factory=MappingEdits)  # current Gate 1 edits
    reading_plan: ReadingPlan | None = None  # how the data is read when no registry adapter does it (Stage 1)
    report_digest: str | None = None  # digest of the current attempt's capability report
    link_sets: dict[str, str] = Field(default_factory=dict)  # link set id -> provider/model label (evidence linking)
    link_set: str | None = None  # the completed link set the data is read with, from the capability report on
    link_digest: str | None = None  # its digest
    description_sets: dict[str, str] = Field(default_factory=dict)  # set id -> provider/model label
    language_digest: str | None = None  # digest of the current attempt's event language (Stage 5)
    item_sets: dict[str, str] = Field(default_factory=dict)  # item set id -> its digest (Stage 6)
    reviews: dict[str, ReviewRecord] = Field(default_factory=dict)  # review id -> its state (Gate 3)
    worked_examples: dict[str, WorkedExampleRecord] = Field(default_factory=dict)  # example id -> what it covers
    packages: dict[str, PackageRecord] = Field(default_factory=dict)  # package id -> what it holds (Stage 7)
    revision: int = 0  # bumped on every save; guards against concurrent updates
    history: list[RunEvent] = Field(default_factory=list)

    @property
    def plan_digest(self) -> str | None:
        return self.reading_plan.digest() if self.reading_plan is not None else None

    @property
    def mapping_digest(self) -> str:
        """How the data is read: the edits, and the reading plan if any. Links, Gate 2 and the
        freeze bind to it, so editing either sends those back."""
        return interpretation_digest(self.mapping_edits.digest(), self.plan_digest)

    @property
    def review_digest(self) -> str:
        return review_digest(self.source_digest, self.mapping_digest)


class IngestSummary(_Strict):
    """What Gate 1 shows: the mapped dataset's identity and every finding."""

    dataset_id: str
    domain: str
    adapter: str
    schema_version: str
    source_digest: str
    mapping_edits: MappingEdits  # the edits applied to produce this summary
    plan_digest: str | None = None  # the reading plan the data was read with (Stage 1)
    episodes: int
    findings: list[Finding]
    ok: bool  # no error-level findings

    @property
    def review_digest(self) -> str:
        return review_digest(self.source_digest, interpretation_digest(self.mapping_edits.digest(), self.plan_digest))


class _Decider(_Strict):
    decided_by: str
    note: str | None = None

    @field_validator("decided_by")
    @classmethod
    def _decider_named(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must name who is deciding")
        return value

    @field_validator("note")
    @classmethod
    def _blank_note_is_none(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return value.strip()


class _Request(_Decider):
    action: Action


class MappingEditRequest(_Decider):
    """Replace the run's mapping edits with ``edits`` (the complete set, not a delta)."""

    edits: MappingEdits
    base_mapping_digest: str  # digest of the edits the person started from


class PlanEditRequest(_Decider):
    """Replace the run's reading plan with ``plan`` (the whole plan, not a delta)."""

    plan: ReadingPlan
    base_mapping_digest: str  # the run's mapping digest the person started from (edits + plan)


class Gate1Request(_Request):
    review_digest: str  # what the decider reviewed: this data read with these edits


class Gate1Decision(_Strict):
    action: Action
    decided_by: str
    decided_at: datetime
    note: str | None
    dataset_id: str
    adapter: str
    schema_version: str
    source_digest: str
    mapping_edits: MappingEdits
    plan_digest: str | None = None  # the reading plan approved with the data (Stage 1)
    review_digest: str
    warnings_shown: int


class FamilyApproval(_Strict):
    family: Family
    # Ids of the family's failed quality requirements: approving a family that is
    # "supported with caveats" means naming each weakness being accepted.
    acknowledged_weaknesses: list[str] = Field(default_factory=list)
    acknowledged_caveats: bool = False


class Gate2Request(_Request):
    report_digest: str  # digest of the capability report the decider reviewed
    families: list[FamilyApproval] = Field(default_factory=list)


class Weakness(_Strict):
    id: str
    description: str
    example_failure: str | None


class ApprovedFamily(_Strict):
    """What later stages (and the package datasheet) inherit from Gate 2."""

    family: Family
    status: Status
    eligible_episode_ids: list[str]
    weaknesses: list[Weakness]
    caveats: list[str]


class Gate2Decision(_Strict):
    action: Action
    decided_by: str
    decided_at: datetime
    note: str | None
    dataset_id: str
    source_digest: str
    mapping_digest: str
    report_digest: str
    checker_version: str
    approved: list[ApprovedFamily]
    declined: list[Family]  # could have been approved, were not
    unavailable: list[Family]  # not supported by the data


class Gate3Request(_Decider):
    """A reviewer's judgments on every sampled item of one review packet."""

    review_id: str
    packet_digest: str  # digest of the packet the reviewer judged
    judgments: list[Judgment]
    token: str | None = None  # designated route: the token sent with the packet
    attestation: bool = False  # self-attested route: the decider ticked ATTESTATION


class Gate3Decision(_Strict):
    route: Route
    decided_by: str
    reviewer: str  # designated: the address the packet was sent to; self-attested: who requested the review
    attestation: str | None  # the statement ticked (self-attested only)
    decided_at: datetime
    note: str | None
    review_id: str
    item_set_id: str
    item_set_digest: str
    packet_digest: str
    rubric_version: str
    judgments: list[Judgment]
    families: list[FamilyResult]
    mapping_errors: list[str]  # items whose judgment names a mapping error
    # packageable: at least one family passed; nothing-passed: none did;
    # back-to-gate1: a mapping error, so the data must be read again before anything is packaged
    outcome: Literal["packageable", "nothing-passed", "back-to-gate1"]
