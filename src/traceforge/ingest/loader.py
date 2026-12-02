"""Read a bundle (folder or .zip) into memory. No domain logic here."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from traceforge.ingest.manifest import Manifest, TableSpec
from traceforge.trace.model import FileOrigin, Finding, Severity, Source

MANIFEST_NAME = "manifest.json"
PLAN_PREFIX = "plan:"  # manifest "adapter": "plan:reading_plan.json" names a reading plan in the bundle
MAX_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
MAX_FILES = 20_000

_MEDIA_TYPES = {
    ".md": "text/markdown",
    ".txt": "text/plain",
    ".html": "text/html",
    ".json": "application/json",
}


class IngestError(Exception):
    """The bundle cannot be read at all."""


@dataclass
class LoadedDocument:
    id: str
    path: str  # relative to the bundle root
    media_type: str
    text: str


@dataclass
class LoadedBundle:
    manifest: Manifest
    tables: dict[str, list[dict[str, Any]]]
    documents: dict[str, LoadedDocument]
    # sha256 over every file the manifest uses (path + content). Gate decisions
    # bind to it, so any edit to the data invalidates them.
    digest: str
    findings: list[Finding] = field(default_factory=list)
    table_origins: dict[str, FileOrigin] = field(default_factory=dict)  # table id -> its file and each row's position
    plan_text: str | None = None  # the reading plan the manifest names ("adapter": "plan:FILE"), part of the data digest

    def row_origin(self, table_id: str, index: int, keys: list[str] | None = None) -> FileOrigin:
        """Where one data row of a table came from, for a source built from that row."""
        origin = self.table_origins[table_id]
        return origin.model_copy(update={"rows": [origin.rows[index]] if origin.rows else None, "keys": keys or []})

    def table_source(self, table_id: str) -> Source:
        return Source(
            id=f"table:{table_id}",
            media_type="application/x-table",
            data=self.tables[table_id],
            license=self.manifest.license,
            origins=[self.table_origins[table_id]],
        )

    def document_source(self, document: LoadedDocument) -> Source:
        return Source(
            id=document.id,
            media_type=document.media_type,
            text=document.text,
            license=self.manifest.license,
            origins=[FileOrigin(path=document.path)],
        )


def load_bundle(path: str | Path) -> LoadedBundle:
    path = Path(path)
    if path.is_dir():
        return _load_dir(path)
    if path.suffix.lower() == ".zip" and path.is_file():
        with tempfile.TemporaryDirectory(prefix="traceforge-") as tmp:
            root = _safe_extract(path, Path(tmp))
            return _load_dir(root)
    raise IngestError(f"{path} is neither a bundle folder nor a .zip file")


def read_manifest(path: str | Path) -> Manifest:
    """Only a bundle's manifest (its description, license and source), without reading the data.
    Finds it where ``load_bundle`` does: at the top, or in the archive's one folder."""
    path = Path(path)
    try:
        if path.is_dir():
            text = (path / MANIFEST_NAME).read_text(encoding="utf-8")
        elif path.suffix.lower() == ".zip" and path.is_file():
            with zipfile.ZipFile(path) as zf:
                names = zf.namelist()
                nested = [n for n in names if n.count("/") == 1 and n.endswith(f"/{MANIFEST_NAME}")]
                if MANIFEST_NAME not in names and len(nested) != 1:
                    raise IngestError(f"archive has no {MANIFEST_NAME} at its top level")
                text = zf.read(MANIFEST_NAME if MANIFEST_NAME in names else nested[0]).decode("utf-8")
        else:
            raise IngestError(f"{path} is neither a bundle folder nor a .zip file")
        return Manifest.model_validate_json(text)
    except (OSError, UnicodeDecodeError, zipfile.BadZipFile) as exc:
        raise IngestError(f"cannot read the manifest of {path}: {exc}") from exc
    except ValidationError as exc:
        raise IngestError(f"invalid manifest: {exc}") from exc


def _safe_extract(archive: Path, dest: Path) -> Path:
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        if len(infos) > MAX_FILES:
            raise IngestError(f"archive has {len(infos)} entries (limit {MAX_FILES})")
        if sum(i.file_size for i in infos) > MAX_UNCOMPRESSED_BYTES:
            raise IngestError("archive is too large once uncompressed")
        dest_resolved = dest.resolve()
        for info in infos:
            target = (dest / info.filename).resolve()
            if not target.is_relative_to(dest_resolved):
                raise IngestError(f"archive entry {info.filename!r} escapes the bundle")
        zf.extractall(dest)
    # Accept both "manifest.json at the top" and "one folder containing it".
    if (dest / MANIFEST_NAME).is_file():
        return dest
    candidates = [p.parent for p in dest.glob(f"*/{MANIFEST_NAME}")]
    if len(candidates) == 1:
        return candidates[0]
    raise IngestError(f"archive has no {MANIFEST_NAME} at its top level")


def _load_dir(root: Path) -> LoadedBundle:
    root = root.resolve()
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise IngestError(f"no {MANIFEST_NAME} in {root}")
    try:
        manifest = Manifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise IngestError(f"invalid manifest: {exc}") from exc

    findings: list[Finding] = []
    hashes = {MANIFEST_NAME: _file_sha256(manifest_path)}
    tables: dict[str, list[dict[str, Any]]] = {}
    table_origins: dict[str, FileOrigin] = {}
    for spec in manifest.tables:
        if spec.id in tables:
            raise IngestError(f"table id {spec.id!r} declared twice")
        table_path = _inside(root, spec.path)
        tables[spec.id], unit, positions, sheet = _read_table(table_path, spec)
        for column in _repeated_columns(table_path, spec, sheet):
            findings.append(Finding(
                severity=Severity.ERROR, code="duplicate-column",
                message=f"{spec.path}{', sheet ' + sheet if sheet else ''}: the column {column!r} appears more than once in the header, "
                        "so only one of them could be read; rename the columns so each is unique",
            ))
        rel = table_path.relative_to(root).as_posix()
        table_origins[spec.id] = FileOrigin(path=rel, sheet=sheet, unit=unit, rows=positions)
        hashes[rel] = _file_sha256(table_path)

    plan_text = None
    if manifest.adapter and manifest.adapter.startswith(PLAN_PREFIX):
        plan_path = _inside(root, manifest.adapter.removeprefix(PLAN_PREFIX).strip())
        if not plan_path.is_file():
            raise IngestError(f"the reading plan {manifest.adapter.removeprefix(PLAN_PREFIX)!r} the manifest names is not in the bundle")
        plan_text = plan_path.read_text(encoding="utf-8")
        hashes[plan_path.relative_to(root).as_posix()] = _file_sha256(plan_path)

    documents: dict[str, LoadedDocument] = {}
    for spec in manifest.documents:
        folder = _inside(root, spec.path)
        if not folder.is_dir():
            raise IngestError(f"document folder {spec.path!r} not found")
        for file in sorted(folder.glob(spec.pattern)):
            if not file.is_file():
                continue
            doc_id = file.stem if spec.id_from == "stem" else file.name
            if doc_id in documents:
                raise IngestError(f"document id {doc_id!r} is not unique")
            raw = file.read_bytes()
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = raw.decode("utf-8", errors="replace")
                findings.append(
                    Finding(
                        severity=Severity.WARNING,
                        code="document-encoding",
                        message=f"{file.name} is not valid UTF-8; undecodable bytes were replaced",
                    )
                )
            rel = file.relative_to(root).as_posix()
            hashes[rel] = hashlib.sha256(raw).hexdigest()
            media_type = spec.media_type or _MEDIA_TYPES.get(file.suffix.lower(), "text/plain")
            documents[doc_id] = LoadedDocument(doc_id, rel, media_type, text)
    digest = hashlib.sha256("".join(f"{p}\0{h}\n" for p, h in sorted(hashes.items())).encode()).hexdigest()
    return LoadedBundle(manifest, tables, documents, digest, findings, table_origins, plan_text)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _inside(root: Path, rel: str) -> Path:
    target = (root / rel).resolve()
    if not target.is_relative_to(root.resolve()):
        raise IngestError(f"path {rel!r} escapes the bundle")
    return target


def _read_table(path: Path, spec: TableSpec) -> tuple[list[dict[str, Any]], str, list[int], str | None]:
    """The data rows, how their positions count, each row's original position, and the sheet read."""
    if not path.is_file():
        raise IngestError(f"table file {spec.path!r} not found")
    fmt = spec.resolved_format()
    try:
        if fmt == "csv":
            with path.open(encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                rows, positions = [], []
                for row in reader:
                    # line_num is the record's last line; a quoted value can span several
                    positions.append(reader.line_num - sum(v.count("\n") for v in row.values() if isinstance(v, str)))
                    rows.append(_blank_to_none(row))
                return rows, "line", positions, None
        if fmt == "jsonl":
            with path.open(encoding="utf-8-sig") as fh:
                numbered = [(n, line) for n, line in enumerate(fh, 1) if line.strip()]
            return [json.loads(line) for _, line in numbered], "line", [n for n, _ in numbered], None
        if fmt == "json":
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict) and isinstance(data.get("records"), list):
                data = data["records"]
            if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
                raise IngestError(f"{spec.path}: JSON table must be a list of objects or {{'records': [...]}}")
            return data, "item", list(range(len(data))), None
        return _read_xlsx(path, spec.sheet)
    except (json.JSONDecodeError, csv.Error, UnicodeDecodeError) as exc:
        raise IngestError(f"cannot parse table {spec.path!r}: {exc}") from exc


def _repeated_columns(path: Path, spec: TableSpec, sheet: str | None) -> list[str]:
    """Header names a CSV or XLSX table repeats (a dict of the row keeps only one of them)."""
    fmt = spec.resolved_format()
    if fmt == "csv":
        with path.open(encoding="utf-8-sig", newline="") as fh:
            header = next(csv.reader(fh), [])
    elif fmt == "xlsx":
        import openpyxl

        wb = openpyxl.load_workbook(io.BytesIO(path.read_bytes()), read_only=True, data_only=True)
        try:
            ws = wb[sheet] if sheet else wb.worksheets[0]
            first = next(ws.iter_rows(max_row=1), ())
            header = [str(c.value).strip() for c in first if c.value is not None]
        finally:
            wb.close()
    else:
        return []
    seen: set[str] = set()
    repeated: list[str] = []
    for name in (h.strip() for h in header):
        if not name:  # unnamed columns are not read at all
            continue
        if name in seen and name not in repeated:
            repeated.append(name)
        seen.add(name)
    return repeated


def _read_xlsx(path: Path, sheet: str | None) -> tuple[list[dict[str, Any]], str, list[int], str | None]:
    import openpyxl

    wb = openpyxl.load_workbook(io.BytesIO(path.read_bytes()), read_only=True, data_only=True)
    try:
        if sheet is not None and sheet not in wb.sheetnames:
            raise IngestError(f"{path.name} has no sheet {sheet!r}")
        ws = wb[sheet] if sheet else wb.worksheets[0]
        rows = ws.iter_rows()
        header = next(rows, None)
        if header is None:
            return [], "row", [], ws.title
        names = [str(c.value).strip() if c.value is not None else None for c in header]
        out, positions = [], []
        for row in rows:
            record = {n: c.value for n, c in zip(names, row) if n}
            if any(v is not None for v in record.values()):
                out.append(_blank_to_none(record))
                positions.append(next(c.row for c in row if c.value is not None))  # the row as the spreadsheet numbers it
        return out, "row", positions, ws.title
    finally:
        wb.close()


def _blank_to_none(record: dict[str, Any]) -> dict[str, Any]:
    return {k: (None if isinstance(v, str) and not v.strip() else v) for k, v in record.items()}
