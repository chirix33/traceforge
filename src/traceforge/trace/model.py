"""The Canonical Trace Record: the one data format every domain is mapped into.

Nothing in this module knows about any specific domain. A physics rollout, a
cyberattack report, and a network log all become the same objects; domain
knowledge lives only in adapters, data-type validators, and vocabularies.

Two pointer fields on every fact are kept deliberately separate:

* ``origin``   -- where the fact itself came from (e.g. the spreadsheet row an
                  annotator filled in). It records *who said so*.
* ``evidence`` -- what in the source material supports the fact (e.g. the
                  sentence in a report, or the state field in a simulator
                  record). It records *what shows it*.

A fact with an origin but no evidence is a label nobody can check against the
material. The evidence check in later stages relies on that distinction.

An evidence pointer is itself gold (given by the source or its adapter) or
derived (placed by TraceForge's evidence linking, and so in need of audit).
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

SCHEMA_VERSION = "0.1.0"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TimeModel(StrEnum):
    """How much the data says about *when* things happen."""

    CONTINUOUS = "continuous"  # numeric time values with a unit (simulator states)
    TIMESTAMPED = "timestamped"  # discrete events with clock times (logs)
    ORDINAL = "ordinal"  # only relative order is known (narrative reports)


class Provenance(StrEnum):
    GOLD = "gold"  # produced by the source itself or its human annotators
    DERIVED = "derived"  # produced by TraceForge (extraction, linking); needs audit
    PREDICTED = "predicted"  # produced by a model; never usable as private truth


class TemporalRelation(StrEnum):
    BEFORE = "before"  # source happens before target
    OVERLAP = "overlap"  # executed together, one supports the other
    CONCURRENT = "concurrent"  # same phase, independent
    UNRELATED = "unrelated"  # explicitly annotated as having no relation


class EventRole(StrEnum):
    OCCURRENCE = "occurrence"  # something that was observed to happen
    INTERVENTION = "intervention"  # an externally scheduled change (e.g. a push)
    CONTROL = "control"  # a declared controller / policy input


class Severity(StrEnum):
    ERROR = "error"  # the record is structurally broken; blocks Gate 1
    WARNING = "warning"  # valid, but limits what can be verified
    INFO = "info"


class Finding(_Strict):
    """A message for the user about the data, produced by an adapter or validator."""

    severity: Severity
    code: str
    message: str
    episode_id: str | None = None


class Pointer(_Strict):
    """A location inside one of the dataset's sources."""

    source_id: str
    kind: Literal["text_span", "json_pointer", "table_cell"]
    start: int | None = None  # text_span: character offsets, end exclusive
    end: int | None = None
    path: str | None = None  # json_pointer: RFC 6901 path
    row: int | None = None  # table_cell: 0-based data row
    column: str | None = None
    # derived: placed by TraceForge's evidence linking, not by the source; needs expert audit
    provenance: Provenance = Provenance.GOLD

    @model_serializer(mode="wrap")
    def _gold_is_implicit(self, handler):
        # Written only when derived, so every record made before linking existed keeps its digest.
        data = handler(self)
        if self.provenance is Provenance.GOLD:
            data.pop("provenance", None)
        return data

    @model_validator(mode="after")
    def _fields_match_kind(self) -> Pointer:
        if self.kind == "text_span":
            if self.start is None or self.end is None:
                raise ValueError("text_span pointer needs start and end")
        elif self.kind == "json_pointer":
            if self.path is None:
                raise ValueError("json_pointer pointer needs path")
        elif self.row is None:
            raise ValueError("table_cell pointer needs row")
        return self


Value = float | int | bool | str | list[float | int]


class Quantity(_Strict):
    """A named value attached to something else (e.g. an event's magnitude)."""

    name: str
    value: Value
    unit: str | None = None
    frame: str | None = None
    entity_id: str | None = None


class _Fact(_Strict):
    provenance: Provenance = Provenance.GOLD
    origin: Pointer | None = None
    evidence: list[Pointer] = Field(default_factory=list)


class FileOrigin(_Strict):
    """A file (part of) a source was read from, as the reader saw it: never a model's claim."""

    path: str  # relative to the bundle root, so no local folder name leaves this machine
    sheet: str | None = None  # a workbook's sheet
    unit: Literal["row", "line", "item"] | None = None  # how ``rows`` count: spreadsheet row, text line, JSON array item
    rows: list[int] | None = None  # the original position of each data row, blank rows counted
    keys: list[str] = Field(default_factory=list)  # a merged record: the top-level keys this file supplied


class Source(_Strict):
    """Raw material that pointers refer into: a document, a record, or a table."""

    id: str
    media_type: str  # e.g. text/markdown, application/json, application/x-table
    text: str | None = None
    data: Any = None
    url: str | None = None
    license: str | None = None
    origins: list[FileOrigin] = Field(default_factory=list)  # the file or files it was read from

    @model_validator(mode="after")
    def _has_content(self) -> Source:
        if self.text is None and self.data is None:
            raise ValueError(f"source {self.id!r} has neither text nor data")
        return self


class Entity(_Strict):
    id: str
    kind: str  # vocabulary term, e.g. "payload", "actor", "host"
    name: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)


class Step(_Strict):
    """One point on the trace's time axis."""

    id: str
    index: int  # storage order; equals time order for CONTINUOUS / TIMESTAMPED
    t: float | None = None
    timestamp: datetime | None = None


class Observation(_Fact):
    """A measured value. Without a step_id it is a static property of the entity."""

    id: str
    entity_id: str
    quantity: str
    value: Value
    unit: str | None = None
    frame: str | None = None
    step_id: str | None = None


class Event(_Fact):
    id: str
    type: str  # vocabulary term, e.g. "T1566" or "push"
    label: str | None = None
    role: EventRole = EventRole.OCCURRENCE
    entity_ids: list[str] = Field(default_factory=list)
    step_id: str | None = None
    end_step_id: str | None = None
    t_start: float | None = None  # continuous time; events can fall between saved steps
    t_end: float | None = None
    parameters: list[Quantity] = Field(default_factory=list)
    scheduled: bool = False  # declared ahead of time, not necessarily realised


class Relation(_Fact):
    """A temporal relation between two events. A pair may carry several."""

    source_id: str
    target_id: str
    relation: TemporalRelation
    label: str  # the dataset's own name for the relation, kept verbatim
    note: str | None = None


class Outcome(_Fact):
    id: str
    name: str
    value: Value
    step_id: str | None = None


class VariantLink(_Strict):
    """Marks an episode as a matched alternative of another (counterfactual pair)."""

    of_episode_id: str
    omitted_intervention_id: str


class Episode(_Strict):
    id: str
    time_model: TimeModel
    time_unit: str | None = None
    split: str | None = None
    source_ids: list[str] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    steps: list[Step] = Field(default_factory=list)
    observations: list[Observation] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    outcomes: list[Outcome] = Field(default_factory=list)
    variant_of: VariantLink | None = None
    # Last step the source itself treats as observed, if it declares one. Later
    # stages may use it as the predictive cutoff; it does not hide anything here.
    declared_cutoff_step_id: str | None = None
    # Free-form, adapter-defined. Three keys have a meaning for later stages:
    #   "context": {name: text} the source provides to explain the episode (public);
    #   "description_focus": [{"entity", "quantity"}] series worth describing first;
    #   "answer_tolerances": [{"entity", "quantity", "metric", "absolute", "relative"}] how
    #       the source scores answers about a series (metric: exact | absolute | euclidean |
    #       rotation_angle); without it, answers are compared exactly.
    metadata: dict[str, Any] = Field(default_factory=dict)


class TraceDataset(_Strict):
    schema_version: str = SCHEMA_VERSION
    dataset_id: str
    domain: str
    adapter: str
    source_digest: str | None = None  # the bundle's digest, set by ingest
    vocabulary: dict[str, str] = Field(default_factory=dict)  # term -> readable name
    sources: dict[str, Source] = Field(default_factory=dict)
    episodes: list[Episode] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)  # from the adapter
