import json
from pathlib import Path

import openpyxl
import pytest

from traceforge.ingest import ingest
from traceforge.trace import Severity, TemporalRelation

REAL_BUNDLE = Path(__file__).resolve().parents[1] / "bundles" / "chronocti-eval"

HEADER = ("report", "T1", "T2", "relation", "comment", "mask")
ROWS = [
    ("r-1", "T1566: Phishing", "T1204: User Execution", "NEXT", None, "train"),
    ("r-1", "T1566: Phishing", "T1204: User Execution", "NEXT", "train", "train"),  # exact duplicate
    ("r-1", "T1204: User Execution", "T1059: Command and Scripting Interpreter", "OVERLAP", "macro", "train"),
    ("r-1", "T1204: User Execution", "T1059: Command and Scripting Interpreter", "NEXT", None, "train"),  # 2nd label
    ("r-1", "T1036: Masquerading", None, None, None, "train"),  # technique without a partner
    ("r-1", "T1059: Command and Scripting Interpreter", "T1105: Ingress Tool Transfer", None, None, "train"),
    ("r-2", "T1082: System Information Discovery", "T1033: System Owner/User Discovery", "CONCURRENT", None, "eval"),
]


def make_bundle(root, rows=ROWS, docs=("r-1", "r-2")):
    root.mkdir()
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(HEADER)
    for r in rows:
        ws.append(r)
    ws.append((None,) * len(HEADER))  # trailing empty row, as in the real file
    wb.save(root / "rel.xlsx")
    (root / "reports").mkdir()
    for d in docs:
        (root / "reports" / f"{d}.md").write_text(f"report {d}", encoding="utf-8")
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "manifest_version": "1",
                "dataset_id": "mini",
                "domain": "cti",
                "adapter": "chronocti",
                "tables": [{"id": "relations", "path": "rel.xlsx"}],
                "documents": [{"path": "reports", "pattern": "*.md"}],
            }
        ),
        encoding="utf-8",
    )
    return root


def test_maps_reports_techniques_and_relations(tmp_path):
    result = ingest(make_bundle(tmp_path / "b"))
    assert result.ok
    ds = result.dataset
    r1, r2 = ds.episodes
    assert (r1.id, r1.split, r1.time_model) == ("r-1", "train", "ordinal")
    assert r2.split == "eval"
    assert r1.source_ids == ["r-1"]
    assert sorted(e.id for e in r1.events) == ["T1036", "T1059", "T1105", "T1204", "T1566"]
    assert ds.vocabulary["T1566"] == "Phishing"

    rels = {(r.source_id, r.target_id, r.relation) for r in r1.relations}
    assert rels == {
        ("T1566", "T1204", TemporalRelation.BEFORE),
        ("T1204", "T1059", TemporalRelation.OVERLAP),
        ("T1204", "T1059", TemporalRelation.BEFORE),
    }
    overlap = next(r for r in r1.relations if r.relation is TemporalRelation.OVERLAP)
    assert overlap.note == "macro" and overlap.label == "OVERLAP"
    assert all(r.note is None for r in r1.relations if r.relation is TemporalRelation.BEFORE)


def test_labels_have_origin_but_no_evidence(tmp_path):
    ds = ingest(make_bundle(tmp_path / "b")).dataset
    rel = ds.episodes[0].relations[0]
    assert rel.evidence == []
    assert rel.origin.kind == "table_cell" and rel.origin.row == 0
    assert ds.sources["table:relations"].data[0]["report"] == "r-1"


def test_findings_report_quality_issues(tmp_path):
    result = ingest(make_bundle(tmp_path / "b"))
    by_code = {f.code: f for f in result.findings}
    assert "1 exact duplicate" in by_code["duplicate-relations"].message
    assert "1 technique pairs" in by_code["multi-label-pairs"].message
    assert by_code["unlabeled-pair"].episode_id == "r-1"
    assert by_code["no-evidence-spans"].severity is Severity.WARNING


def test_missing_report_text_blocks_gate_1(tmp_path):
    result = ingest(make_bundle(tmp_path / "b", docs=("r-1",)))
    assert not result.ok
    assert [(f.code, f.episode_id) for f in result.findings if f.severity is Severity.ERROR] == [
        ("missing-document", "r-2")
    ]


def test_bad_values_are_errors(tmp_path):
    rows = [
        ("r-1", "Phishing", "T1204: User Execution", "NEXT", None, "train"),
        ("r-1", "T1566: Phishing", "T1204: User Execution", "LATER", None, "train"),
        ("r-1", "T1566: Phishing", "T1059", "NEXT", None, "eval"),
    ]
    result = ingest(make_bundle(tmp_path / "b", rows=rows, docs=("r-1",)))
    errors = sorted(f.code for f in result.findings if f.severity is Severity.ERROR)
    assert errors == ["bad-technique", "mixed-split", "unknown-relation"]


@pytest.mark.skipif(not REAL_BUNDLE.is_dir(), reason="run scripts/make_chronocti_bundle.py first")
def test_real_chronocti_evaluation_set():
    result = ingest(REAL_BUNDLE)
    assert result.ok
    ds = result.dataset
    assert len(ds.episodes) == 94
    assert sum(e.split == "eval" for e in ds.episodes) == 21
    assert all(e.source_ids for e in ds.episodes)
    assert sum(len(e.relations) for e in ds.episodes) == 1946
    cycles = {f.episode_id for f in result.findings if f.code == "before-cycle"}
    assert len(cycles) == 27
