import json
import zipfile

import pytest

from traceforge.ingest import IngestError, ingest, load_bundle


def write_bundle(root, manifest, files):
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


def manifest(**overrides):
    m = {
        "manifest_version": "1",
        "dataset_id": "t",
        "domain": "test",
        "tables": [{"id": "rows", "path": "rows.csv"}],
    }
    m.update(overrides)
    return m


def test_reads_csv_json_jsonl_and_documents(tmp_path):
    m = manifest(
        tables=[
            {"id": "a", "path": "a.csv"},
            {"id": "b", "path": "b.json"},
            {"id": "c", "path": "data/c.jsonl"},
        ],
        documents=[{"path": "docs", "pattern": "*.md"}],
    )
    files = {
        "a.csv": "x,y\n1,\n2,b\n",
        "b.json": json.dumps({"records": [{"k": 1}]}),
        "data/c.jsonl": '{"k": 1}\n\n{"k": 2}\n',
        "docs/r-1.md": "# report one",
        "docs/skip.txt": "not matched",
    }
    bundle = load_bundle(write_bundle(tmp_path / "b", m, files))
    assert bundle.tables["a"] == [{"x": "1", "y": None}, {"x": "2", "y": "b"}]
    assert bundle.tables["b"] == [{"k": 1}]
    assert bundle.tables["c"] == [{"k": 1}, {"k": 2}]
    assert list(bundle.documents) == ["r-1"]
    assert bundle.documents["r-1"].media_type == "text/markdown"
    assert bundle.documents["r-1"].path == "docs/r-1.md"


def test_zip_bundle_with_wrapping_folder(tmp_path):
    root = write_bundle(tmp_path / "inner", manifest(), {"rows.csv": "x\n1\n"})
    archive = tmp_path / "upload.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for f in root.rglob("*"):
            zf.write(f, f"inner/{f.relative_to(root).as_posix()}")
    assert load_bundle(archive).tables["rows"] == [{"x": "1"}]


def test_zip_entries_cannot_escape(tmp_path):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("manifest.json", json.dumps(manifest()))
        zf.writestr("../outside.csv", "x\n1\n")
    with pytest.raises(IngestError, match="escapes"):
        load_bundle(archive)


def test_manifest_paths_must_stay_inside(tmp_path):
    root = write_bundle(tmp_path / "b", manifest(tables=[{"id": "r", "path": "../rows.csv"}]), {})
    with pytest.raises(IngestError, match="invalid manifest"):
        load_bundle(root)


def test_missing_manifest_and_missing_table(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(IngestError, match="no manifest.json"):
        load_bundle(tmp_path / "empty")
    with pytest.raises(IngestError, match="not found"):
        load_bundle(write_bundle(tmp_path / "b", manifest(), {}))


def test_json_table_must_be_records(tmp_path):
    root = write_bundle(tmp_path / "b", manifest(tables=[{"id": "r", "path": "r.json"}]), {"r.json": "[1, 2]"})
    with pytest.raises(IngestError, match="list of objects"):
        load_bundle(root)


def test_unknown_adapter_and_missing_adapter(tmp_path):
    root = write_bundle(tmp_path / "b", manifest(), {"rows.csv": "x\n1\n"})
    with pytest.raises(IngestError, match="no reading plan was given"):
        ingest(root)
    root = write_bundle(tmp_path / "c", manifest(adapter="nope"), {"rows.csv": "x\n1\n"})
    with pytest.raises(IngestError, match="unknown adapter"):
        ingest(root)
    root = write_bundle(tmp_path / "d", manifest(adapter="chronocti"), {"rows.csv": "x\n1\n"})
    with pytest.raises(IngestError, match="needs a table"):
        ingest(root)


def test_digest_tracks_content_not_location(tmp_path):
    files = {"rows.csv": "x\n1\n", "docs/a.md": "alpha"}
    m = manifest(documents=[{"path": "docs"}])
    one = load_bundle(write_bundle(tmp_path / "one", m, files)).digest
    two = load_bundle(write_bundle(tmp_path / "two", m, files)).digest
    assert one == two
    archive = tmp_path / "b.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for f in (tmp_path / "one").rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(tmp_path / "one").as_posix())
    assert load_bundle(archive).digest == one
    (tmp_path / "two" / "docs" / "a.md").write_text("alpha!", encoding="utf-8")
    assert load_bundle(tmp_path / "two").digest != one
