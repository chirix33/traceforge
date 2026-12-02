"""ChronoCTI adapter (Rahman et al., 2024, arXiv:2401.01883).

Expects a table ``relations`` with columns report, T1, T2, relation and
optionally comment and mask, plus the report texts as documents whose ids
match the ``report`` column.

Mapping:
  report               -> Episode (time model ORDINAL, split from ``mask``)
  technique in report  -> Event (type = ATT&CK id, one per technique per report)
  T1, T2, relation     -> Relation (NEXT -> before, OVERLAP -> overlap, ...)

The gold labels say which techniques are related, not which sentence shows
it, so events and relations get an ``origin`` (the spreadsheet row) and no
``evidence``. Recovering supporting sentences is a later, derived stage.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Any

from traceforge.trace.model import (
    Entity,
    Episode,
    Event,
    Finding,
    Pointer,
    Relation,
    Severity,
    Source,
    TemporalRelation,
    TimeModel,
    TraceDataset,
)

if TYPE_CHECKING:
    from traceforge.ingest.edits import MappingEdits
    from traceforge.ingest.loader import LoadedBundle

TABLE_ID = "relations"
REQUIRED_COLUMNS = ("report", "T1", "T2", "relation")

# Both the released spreadsheet's names and the paper's names (Table 1).
RELATION_LABELS = {
    "NEXT": TemporalRelation.BEFORE,
    "BEFORE": TemporalRelation.BEFORE,
    "OVERLAP": TemporalRelation.OVERLAP,
    "SIMULTANEOUS-OVERLAP": TemporalRelation.OVERLAP,
    "CONCURRENT": TemporalRelation.CONCURRENT,
    "NULL": TemporalRelation.UNRELATED,
}
SPLIT_VALUES = {"train", "eval", "test", "dev"}

_TECHNIQUE = re.compile(r"^\s*(T\d{4}(?:\.\d{3})?)\s*(?::\s*(.*?))?\s*$")
_ACTOR = "adversary"


class ChronoCTIAdapter:
    name = "chronocti"
    domain = "cti"

    def map(self, bundle: LoadedBundle, edits: MappingEdits) -> TraceDataset:
        # Labels named at Gate 1 extend the known ones, so an unfamiliar label is
        # kept for the person to interpret instead of being dropped.
        labels = {**RELATION_LABELS, **{k.strip().upper(): v for k, v in edits.relation_labels.items()}}
        findings: list[Finding] = []
        rows = bundle.tables.get(TABLE_ID)
        if rows is None:
            raise ValueError(f"chronocti adapter needs a table with id {TABLE_ID!r}")
        missing = [c for c in REQUIRED_COLUMNS if rows and c not in rows[0]]
        if missing:
            raise ValueError(f"table {TABLE_ID!r} lacks columns {missing}")

        table_source = f"table:{TABLE_ID}"
        sources: dict[str, Source] = {table_source: bundle.table_source(TABLE_ID)}
        for doc in bundle.documents.values():
            sources[doc.id] = bundle.document_source(doc)

        vocabulary: dict[str, str] = {}
        by_report: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        for i, row in enumerate(rows):
            report = row.get("report")
            if report is None:
                findings.append(_f(Severity.WARNING, "row-without-report", f"row {i} has no report id; skipped"))
                continue
            by_report[str(report).strip()].append((i, row))

        episodes = []
        dup_total = 0
        multi_label_pairs = 0
        for report, report_rows in by_report.items():
            ep, dups, multi = self._episode(report, report_rows, table_source, vocabulary, labels, findings)
            if report in bundle.documents:
                ep.source_ids.append(report)
            else:
                findings.append(_f(Severity.ERROR, "missing-document", "no report text for this episode", report))
            episodes.append(ep)
            dup_total += dups
            multi_label_pairs += multi

        for doc_id in sorted(set(bundle.documents) - set(by_report)):
            findings.append(
                _f(Severity.WARNING, "unlabeled-document", f"document {doc_id!r} has no labelled relations")
            )
        if dup_total:
            findings.append(_f(Severity.INFO, "duplicate-relations", f"{dup_total} exact duplicate relation rows merged"))
        if multi_label_pairs:
            findings.append(
                _f(
                    Severity.INFO,
                    "multi-label-pairs",
                    f"{multi_label_pairs} technique pairs carry more than one relation; "
                    "techniques recur within a report and the labels do not separate occurrences",
                )
            )
        findings.append(
            _f(
                Severity.WARNING,
                "no-evidence-spans",
                "relations come with annotator labels only; no sentence in the report is linked "
                "to any relation, so answers cannot yet be checked against the text",
            )
        )
        return TraceDataset(
            dataset_id=bundle.manifest.dataset_id,
            domain=self.domain,
            adapter=self.name,
            vocabulary=vocabulary,
            sources=sources,
            episodes=episodes,
            findings=findings,
        )

    def _episode(
        self,
        report: str,
        rows: list[tuple[int, dict[str, Any]]],
        table_source: str,
        vocabulary: dict[str, str],
        labels: dict[str, TemporalRelation],
        findings: list[Finding],
    ) -> tuple[Episode, int, int]:
        events: dict[str, Event] = {}
        relations: dict[tuple[str, str, TemporalRelation], Relation] = {}
        splits: set[str] = set()
        dups = 0

        def origin(i: int, column: str | None = None) -> Pointer:
            return Pointer(source_id=table_source, kind="table_cell", row=i, column=column)

        def technique(cell: Any, i: int, column: str) -> str | None:
            if cell is None:
                return None
            m = _TECHNIQUE.match(str(cell))
            if not m:
                findings.append(
                    _f(Severity.ERROR, "bad-technique", f"row {i}: {column}={cell!r} is not an ATT&CK id", report)
                )
                return None
            tid, name = m.group(1), m.group(2)
            if name:
                vocabulary.setdefault(tid, name)
            if tid not in events:
                events[tid] = Event(
                    id=tid,
                    type=tid,
                    label=vocabulary.get(tid),
                    entity_ids=[_ACTOR],
                    origin=origin(i, column),
                )
            return tid

        for i, row in rows:
            mask = row.get("mask")
            if mask is not None:
                splits.add(str(mask).strip())
            a = technique(row.get("T1"), i, "T1")
            b = technique(row.get("T2"), i, "T2")
            label = row.get("relation")
            if a is None or b is None:
                continue  # a technique occurrence without a partner
            if label is None:
                findings.append(
                    _f(Severity.WARNING, "unlabeled-pair", f"row {i}: pair ({a}, {b}) has no relation label", report)
                )
                continue
            rel = labels.get(str(label).strip().upper())
            if rel is None:
                findings.append(
                    _f(
                        Severity.ERROR,
                        "unknown-relation",
                        f"row {i}: unknown relation {label!r}; say what it means at Gate 1 (relation_labels)",
                        report,
                    )
                )
                continue
            key = (a, b, rel)
            if key in relations:
                dups += 1
                continue
            comment = row.get("comment")
            note = None if comment is None or str(comment).strip().lower() in SPLIT_VALUES else str(comment)
            relations[key] = Relation(
                source_id=a,
                target_id=b,
                relation=rel,
                label=str(label).strip(),
                note=note,
                origin=origin(i, "relation"),
            )

        if len(splits) > 1:
            findings.append(_f(Severity.ERROR, "mixed-split", f"rows disagree on split: {sorted(splits)}", report))
        labels_per_pair = Counter((a, b) for a, b, _ in relations)
        multi = sum(1 for n in labels_per_pair.values() if n > 1)

        ep = Episode(
            id=report,
            time_model=TimeModel.ORDINAL,
            split=next(iter(splits)) if len(splits) == 1 else None,
            entities=[Entity(id=_ACTOR, kind="actor", name="adversary")],
            events=list(events.values()),
            relations=list(relations.values()),
        )
        return ep, dups, multi


def _f(severity: Severity, code: str, message: str, episode_id: str | None = None) -> Finding:
    return Finding(severity=severity, code=code, message=message, episode_id=episode_id)
