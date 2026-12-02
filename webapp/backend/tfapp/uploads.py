"""Turns uploaded files into a bundle TraceForge can read.

The frozen core trusts a manifest's document pattern, so a pattern such as ``../../x`` would read
files outside the bundle. The app therefore never passes an uploaded manifest through: it stores
every file under a name it checked and writes the manifest itself.
"""

from __future__ import annotations

import json
import re
import shutil
import zipfile
from pathlib import Path, PurePosixPath

from pydantic import ValidationError
from traceforge.ingest.manifest import Manifest

from . import config

TABLES = {".csv", ".json", ".jsonl", ".xlsx"}
DOCS = {".txt", ".md"}
_NAME = re.compile(r"[^A-Za-z0-9._-]+")


class UploadError(ValueError):
    pass


def safe_name(name: str) -> str:
    base = PurePosixPath(name.replace("\\", "/")).name
    base = _NAME.sub("_", base).lstrip(".")[-100:]
    return base or "file"


def _check_xlsx(path: Path) -> None:
    """An .xlsx is a zip, so it gets the same expansion limits."""
    try:
        with zipfile.ZipFile(path) as zf:
            infos = zf.infolist()
            if len(infos) > 2000 or sum(i.file_size for i in infos) > config.MAX_UNPACKED:
                raise UploadError(f"{path.name} is too large once unpacked")
    except zipfile.BadZipFile as exc:
        raise UploadError(f"{path.name} is not a valid Excel file") from exc


def unpack(archive: Path, dest: Path) -> None:
    """Extract with a real byte count, regular files only, and no path outside ``dest``."""
    dest.mkdir(parents=True, exist_ok=True)
    root, total = dest.resolve(), 0
    try:
        with zipfile.ZipFile(archive) as zf:
            infos = [i for i in zf.infolist() if not i.is_dir() and "__MACOSX" not in i.filename and not i.filename.endswith(".DS_Store")]
            if len(infos) > config.MAX_FILES:
                raise UploadError(f"the zip holds {len(infos)} files; the limit is {config.MAX_FILES}")
            for info in infos:
                parts = PurePosixPath(info.filename.replace("\\", "/"))
                if parts.is_absolute() or ".." in parts.parts or ":" in info.filename:
                    raise UploadError("the zip holds an unsafe path")
                if info.flag_bits & 1:
                    raise UploadError("password-protected zips cannot be read")
                target = (dest / Path(*parts.parts)).resolve()
                if not target.is_relative_to(root):
                    raise UploadError("the zip holds an unsafe path")
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, target.open("wb") as out:
                    while chunk := src.read(1 << 16):
                        total += len(chunk)
                        if total > config.MAX_UNPACKED:
                            raise UploadError(f"the zip unpacks to more than {config.MAX_UNPACKED // config.MB} MB")
                        out.write(chunk)
    except UploadError:
        raise
    except (zipfile.BadZipFile, OSError, RuntimeError, NotImplementedError, EOFError, ValueError) as exc:
        raise UploadError("the zip could not be opened") from exc


def build_bundle(files: list[Path], bundle: Path, *, name: str, domain: str, description: str | None, license_: str | None) -> None:
    """Write a clean bundle from loose files, or from one zip. ``files`` are already on disk."""
    work = bundle.parent / "unpacked"
    shutil.rmtree(work, ignore_errors=True)
    shutil.rmtree(bundle, ignore_errors=True)
    bundle.mkdir(parents=True)
    given: Manifest | None = None
    try:
        zips = [f for f in files if f.suffix.lower() == ".zip"]
        if zips and len(files) > 1:
            raise UploadError("upload one zip, or loose files, but not both")
        base = work
        if zips:
            unpack(zips[0], work)
            members = sorted(p for p in work.rglob("*") if p.is_file())
            found = [p for p in members if p.name == "manifest.json" and len(p.relative_to(work).parts) <= 2]
            if found:
                base = found[0].parent
                try:
                    given = Manifest.model_validate_json(found[0].read_text(encoding="utf-8-sig"))
                except (ValidationError, UnicodeDecodeError) as exc:
                    raise UploadError("the manifest.json in the zip is not valid") from exc
            members = [p for p in members if p.name != "manifest.json"]
        else:
            members = list(files)
        # An uploaded manifest only says which files are tables and names their ids and sheets.
        listed = {(base / t.path).resolve(): t for t in given.tables} if given else {}
        tables: list[dict] = []
        used: set[str] = set()
        docs = 0
        for path in members:
            ext = path.suffix.lower()
            if ext in TABLES and (not listed or path.resolve() in listed):
                spec = listed.get(path.resolve())
                if ext == ".xlsx":
                    _check_xlsx(path)
                fname = safe_name(path.name)
                if fname.lower() in used:
                    fname = f"{len(used)}_{fname}"
                used.add(fname.lower())
                shutil.copyfile(path, bundle / fname)
                wanted = spec.id if spec else Path(fname).stem
                tid = re.sub(r"[^A-Za-z0-9_]+", "_", wanted)[:40] or "table"
                if any(t["id"] == tid for t in tables):
                    tid = f"{tid}_{len(tables) + 1}"
                tables.append({"id": tid, "path": fname, **({"sheet": spec.sheet} if spec and spec.sheet else {})})
            elif ext in DOCS and (given is None or given.documents):
                (bundle / "documents").mkdir(exist_ok=True)
                out = bundle / "documents" / safe_name(path.name)
                if out.exists():
                    raise UploadError(f"two documents are named {out.name}")
                shutil.copyfile(path, out)
                docs += 1
        if not tables:
            raise UploadError("No table was found. Add a CSV, JSON, JSONL or XLSX file.")
        if len(tables) > 20:
            raise UploadError("A dataset can have at most 20 tables.")
        manifest: dict = {
            "manifest_version": "1",
            "dataset_id": re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-")[:60] or "dataset",
            "domain": domain,
            "tables": tables,
        }
        if docs:
            manifest["documents"] = [{"path": "documents", "pattern": "*"}]
        text = description or (given.description if given else None)
        if text:
            manifest["description"] = text[:4000]
        licence = license_ or (given.license if given else None)
        if licence:
            manifest["license"] = licence[:300]
        if given and given.answer_tolerances:
            manifest["answer_tolerances"] = [t.model_dump(exclude_none=True) for t in given.answer_tolerances[:50]]
        Manifest.model_validate(manifest)
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    except ValidationError as exc:
        raise UploadError("The dataset could not be described.") from exc
    finally:
        shutil.rmtree(work, ignore_errors=True)
