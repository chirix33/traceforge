"""Ingest: bundle on disk -> reader -> Gate 1 edits -> TraceDataset + findings for Gate 1.

The reader is the manifest's registry adapter, or a reading plan (Stage 1): one given by the
caller (proposed by the ingestion agent or edited at Gate 1), or one the manifest names inside
the bundle (``"adapter": "plan:reading_plan.json"``). A plan given by the caller wins, so a
dataset with an adapter can also be read "as unknown" (the Stage 1 evaluation does this).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from traceforge.adapters import get_adapter
from traceforge.ingest.checks import fact_findings, tolerance_findings
from traceforge.ingest.edits import EditError, MappingEdits, apply_edits
from traceforge.ingest.loader import PLAN_PREFIX, IngestError, LoadedBundle, load_bundle, read_manifest
from traceforge.ingest.manifest import DocumentSpec, Manifest, TableSpec
from traceforge.ingest.plan import ReadingPlan
from traceforge.ingest.plan_reader import PlanError, execute
from traceforge.trace import Finding, Severity, TraceDataset, validate_dataset


class PlanNotExecutable(IngestError):
    """The reading plan cannot be executed on this bundle (it names a table that is not there)."""


@dataclass
class IngestResult:
    dataset: TraceDataset
    findings: list[Finding]  # loader + reader + edits + structural validation
    edits: MappingEdits  # the edits actually applied
    plan: ReadingPlan | None = None  # the reading plan used, when no registry adapter read the data

    @property
    def ok(self) -> bool:
        """True when nothing blocks Gate 1 (warnings are shown, not blocking)."""
        return not any(f.severity is Severity.ERROR for f in self.findings)


def bundled_plan(bundle: LoadedBundle) -> ReadingPlan | None:
    """The reading plan the manifest names inside the bundle, if any."""
    if bundle.plan_text is None:
        return None
    try:
        return ReadingPlan.model_validate_json(bundle.plan_text)
    except ValidationError as exc:
        raise IngestError(f"the reading plan {bundle.manifest.adapter!r} is not valid: {exc}") from exc


def read_dataset(bundle: LoadedBundle, edits: MappingEdits, plan: ReadingPlan | None = None) -> tuple[TraceDataset, ReadingPlan | None]:
    """The bundle read by ``plan``, else by the manifest's plan or adapter, with the manifest's
    answer tolerances on every episode. Raises IngestError."""
    dataset, used = _read(bundle, edits, plan)
    return with_manifest_tolerances(dataset, bundle.manifest), used


def with_manifest_tolerances(dataset: TraceDataset, manifest: Manifest) -> TraceDataset:
    """Add the manifest's tolerances to each episode's ``answer_tolerances``, after any the episode
    carries itself, so an adapter's reading and a reading plan's get the same ones."""
    if not manifest.answer_tolerances:
        return dataset
    declared = [t.model_dump(exclude_none=True) for t in manifest.answer_tolerances]
    for ep in dataset.episodes:
        ep.metadata["answer_tolerances"] = [*(ep.metadata.get("answer_tolerances") or []), *declared]
    return dataset


def _read(bundle: LoadedBundle, edits: MappingEdits, plan: ReadingPlan | None) -> tuple[TraceDataset, ReadingPlan | None]:
    plan = plan or bundled_plan(bundle)
    if plan is not None:
        reading = plan
        if edits.relation_labels:  # like an adapter, the reader takes Gate 1's label meanings into account
            reading = plan.model_copy(deep=True)
            for rule in reading.relations:
                rule.meaning = {**rule.meaning, **edits.relation_labels}
        try:
            return execute(bundle, reading), plan
        except PlanError as exc:
            raise PlanNotExecutable(f"the reading plan cannot be executed: {exc}") from exc
    if bundle.manifest.adapter is None:
        raise IngestError(
            "the manifest names no adapter and no reading plan was given; propose one with the "
            "ingestion agent (propose-plan) or name a registry adapter"
        )
    try:
        return get_adapter(bundle.manifest.adapter).map(bundle, edits), None
    except (KeyError, ValueError) as exc:  # unknown adapter, or tables it cannot use
        raise IngestError(str(exc).strip("'\"")) from exc


def ingest(
    path: str | Path, edits: MappingEdits | None = None, strict_edits: bool = True, plan: ReadingPlan | None = None
) -> IngestResult:
    """Load, read, apply Gate 1 edits and validate a bundle.

    Raises IngestError if the bundle cannot be read at all, and EditError if
    ``strict_edits`` and an edit refers to something not in the data."""
    edits = edits or MappingEdits()
    bundle = load_bundle(path)
    dataset, used = read_dataset(bundle, edits, plan)
    dataset.source_digest = bundle.digest
    edit_findings, applied = apply_edits(dataset, edits, strict=strict_edits)
    findings = [*bundle.findings, *dataset.findings, *edit_findings, *validate_dataset(dataset),
                *tolerance_findings(dataset, bundle.manifest), *fact_findings(dataset)]
    return IngestResult(dataset, findings, applied, used)


__all__ = [
    "PLAN_PREFIX",
    "DocumentSpec",
    "EditError",
    "IngestError",
    "IngestResult",
    "LoadedBundle",
    "Manifest",
    "MappingEdits",
    "PlanNotExecutable",
    "ReadingPlan",
    "TableSpec",
    "apply_edits",
    "bundled_plan",
    "ingest",
    "load_bundle",
    "read_dataset",
    "read_manifest",
]
