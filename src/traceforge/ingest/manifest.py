"""The bundle manifest: what a user uploads alongside their data.

A bundle is a folder (or .zip of one) containing ``manifest.json``, one or
more record tables, and optionally a folder of documents the tables refer to
by id. Example::

    {
      "manifest_version": "1",
      "dataset_id": "chronocti-eval",
      "domain": "cti",
      "adapter": "chronocti",
      "tables": [{"id": "relations", "path": "temporal_relation_dataset.xlsx"}],
      "documents": [{"path": "reports", "pattern": "*.md"}]
    }
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

TableFormat = Literal["csv", "json", "jsonl", "xlsx"]

_EXTENSIONS: dict[str, TableFormat] = {
    ".csv": "csv",
    ".json": "json",
    ".jsonl": "jsonl",
    ".xlsx": "xlsx",
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _relative_path(value: str) -> str:
    p = PurePosixPath(value.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"path {value!r} must be relative and stay inside the bundle")
    return str(p)


class TableSpec(_Strict):
    id: str
    path: str
    format: TableFormat | None = None  # inferred from the extension when omitted
    sheet: str | None = None  # xlsx only; defaults to the first sheet

    @field_validator("path")
    @classmethod
    def _check_path(cls, v: str) -> str:
        return _relative_path(v)

    def resolved_format(self) -> TableFormat:
        if self.format:
            return self.format
        suffix = PurePosixPath(self.path).suffix.lower()
        if suffix not in _EXTENSIONS:
            raise ValueError(f"cannot infer table format from {self.path!r}; set 'format'")
        return _EXTENSIONS[suffix]


class DocumentSpec(_Strict):
    path: str  # folder inside the bundle
    pattern: str = "*"
    id_from: Literal["stem", "name"] = "stem"  # document id = file stem or full name
    media_type: str | None = None  # inferred from the extension when omitted

    @field_validator("path")
    @classmethod
    def _check_path(cls, v: str) -> str:
        return _relative_path(v)


class AnswerTolerance(_Strict):
    """How far an answer about a series may be from the reference and still count, declared once by
    the data owner. It applies to every reading of the bundle, by an adapter or by a reading plan.
    The radius is ``absolute`` (in ``unit``) plus ``relative`` times the reference's size."""

    quantity: str
    entity: str | None = None  # None: this quantity of every entity
    unit: str | None = None  # applies only to series in this unit, when given
    metric: Literal["absolute", "euclidean"] = "absolute"
    absolute: float = Field(default=0.0, ge=0)
    relative: float = Field(default=0.0, ge=0)


class Manifest(_Strict):
    manifest_version: Literal["1"]
    dataset_id: str
    domain: str
    # a registry adapter; "plan:FILE" for a reading plan shipped in the bundle; None -> a plan must be
    # given (Stage 1: the ingestion agent proposes one)
    adapter: str | None = None
    tables: list[TableSpec] = Field(min_length=1)
    documents: list[DocumentSpec] = Field(default_factory=list)
    description: str | None = None  # also the optional dataset context for the ingestion agent (D14)
    license: str | None = None
    source_url: str | None = None
    # scoring tolerances for numeric answers; a tolerance an episode carries itself (a source's
    # own per-question answer spec) comes first
    answer_tolerances: list[AnswerTolerance] = Field(default_factory=list)
