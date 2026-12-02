import json
from pathlib import Path

import openpyxl
import pytest

from test_chronocti_adapter import make_bundle as make_cti_bundle
from test_ingest import manifest, write_bundle
from test_simphysqa_adapter import DRIVING
from traceforge.ingest import ingest, load_bundle
from traceforge.review import excerpt
from traceforge.review.packet import where_in_files
from traceforge.trace.model import Pointer

REAL_CTI = Path(__file__).parents[1] / "bundles" / "chronocti-eval"


def test_each_format_keeps_the_rows_original_position(tmp_path):
    m = manifest(
        tables=[
            {"id": "a", "path": "data/a.csv"},
            {"id": "b", "path": "b.json"},
            {"id": "c", "path": "c.jsonl"},
            {"id": "d", "path": "d.xlsx", "sheet": "Labels"},
        ]
    )
    files = {
        "data/a.csv": 'x,y\n1,one\n\n"2",two\n3,"three\nlines"\n4,four\n',  # a blank line; a value over two lines
        "b.json": json.dumps({"records": [{"k": 1}, {"k": 2}]}),
        "c.jsonl": '{"k": 1}\n\n\n{"k": 2}\n',
    }
    root = write_bundle(tmp_path / "b", m, files)
    wb = openpyxl.Workbook()
    wb.active.title = "Other"
    ws = wb.create_sheet("Labels")
    ws.append(("x", "y"))
    ws.append((1, "one"))
    ws.append((None, None))
    ws.append((None, None))
    ws.append((2, "two"))
    wb.save(root / "d.xlsx")
    bundle = load_bundle(root)
    seen = {t: (o.path, o.sheet, o.unit, o.rows) for t, o in bundle.table_origins.items()}
    assert seen == {
        "a": ("data/a.csv", None, "line", [2, 4, 5, 7]),
        "b": ("b.json", None, "item", [0, 1]),
        "c": ("c.jsonl", None, "line", [1, 4]),
        "d": ("d.xlsx", "Labels", "row", [2, 5]),
    }
    assert [r["x"] for r in bundle.tables["d"]] == [1, 2]  # blank rows are still dropped from the data


def test_evidence_names_the_file_row_and_column(tmp_path):
    rows = [("r-1", "T1566: Phishing", "T1204: User Execution", "NEXT", None, "eval")]
    result = ingest(make_cti_bundle(tmp_path / "b", rows=rows, docs=("r-1",)))
    sources = result.dataset.sources
    cell = excerpt(Pointer(source_id="table:relations", kind="table_cell", row=0, column="T2"), sources)
    assert cell.pointer == "rel.xlsx, sheet Sheet, row 2, column T2"
    assert cell.internal == "table:relations row 0 column T2" and cell.text == '"T1204: User Execution"'
    span = excerpt(Pointer(source_id="r-1", kind="text_span", start=0, end=6), sources)
    assert span.pointer == "reports/r-1.md, sentence 1" and span.kind == "text_span" and not span.derived
    # no local folder name anywhere
    assert all(not Path(o.path).is_absolute() and str(tmp_path) not in o.path for s in sources.values() for o in s.origins)


def test_a_source_that_does_not_say_keeps_its_own_name(tmp_path):
    result = ingest(make_cti_bundle(tmp_path / "b"))
    table = result.dataset.sources["table:relations"]
    bare = table.model_copy(update={"origins": []})
    pointer = Pointer(source_id="table:relations", kind="table_cell", row=0, column="T2")
    assert where_in_files(pointer, bare) is None
    assert excerpt(pointer, {"table:relations": bare}).pointer == "table:relations row 0 column T2"
    assert where_in_files(pointer, None) is None


def test_a_merged_record_names_the_file_that_supplied_the_key(tmp_path):
    root = tmp_path / "b"
    root.mkdir()
    parts = {
        "inputs": {k: DRIVING[k] for k in ("schema_version", "sample_id", "input")},
        "references": {"sample_id": DRIVING["sample_id"], "reference": DRIVING["reference"]},
        "evaluator": {"sample_id": DRIVING["sample_id"], "metadata": DRIVING["metadata"]},
    }
    for name, row in parts.items():
        (root / f"{name}.jsonl").write_text("\n" * (name == "references") + json.dumps(row), encoding="utf-8")
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "manifest_version": "1",
                "dataset_id": "split",
                "domain": "physics_simulation",
                "adapter": "simphysqa",
                "tables": [{"id": n, "path": f"{n}.jsonl"} for n in parts],
            }
        ),
        encoding="utf-8",
    )
    sources = ingest(root).dataset.sources
    sid = f"record:{DRIVING['sample_id']}"
    assert [o.path for o in sources[sid].origins] == ["inputs.jsonl", "references.jsonl", "evaluator.jsonl"]

    def where(path):
        return where_in_files(Pointer(source_id=sid, kind="json_pointer", path=path), sources[sid])

    assert where("/reference/states/0") == "references.jsonl, line 2, at /reference/states/0"  # its leading blank line counts
    assert where("/input/question") == "inputs.jsonl, line 1, at /input/question"
    assert where("/metadata/validation") == "evaluator.jsonl, line 1, at /metadata/validation"


@pytest.mark.skipif(not REAL_CTI.is_dir(), reason="the real ChronoCTI bundle is not on this machine")
def test_the_real_chronocti_row_is_the_one_excel_shows():
    sources = ingest(REAL_CTI).dataset.sources
    cell = excerpt(Pointer(source_id="table:relations", kind="table_cell", row=718, column="T2"), sources)
    assert cell.pointer == "temporal_relation_dataset.xlsx, sheet Sheet1, row 720, column T2"
    assert cell.text == '"T1105: Ingress Tool Transfer"'
    ws = openpyxl.load_workbook(REAL_CTI / "temporal_relation_dataset.xlsx", read_only=True)["Sheet1"]
    assert next(ws.iter_rows(min_row=720, max_row=720, values_only=True))[2] == "T1105: Ingress Tool Transfer"
