"""A small, capped look at a bundle: its files, the first records of each table, and its documents.

It is written for any bundle, with no code for one dataset. Every file it reads is checked to lie
inside the bundle first, including the files a document pattern matches, because the frozen core
follows a manifest's pattern without that check.

Each value becomes a node the page draws as a tree:

    {"s": text, "cut": full length if shortened}   {"n": number}   {"b": true}   {"z": null}
    {"l": [nodes], "more": items left out}          {"o": [[key, node], ...], "more": keys left out}
    {"deep": "list" | "object", "size": n}          what lies below the depth limit
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from traceforge.ingest import load_bundle
from traceforge.ingest.manifest import Manifest

from .uploads import UploadError

RECORDS = 20        # first records shown per table
LIST_ITEMS = 5      # first items shown of any list
KEYS = 40           # keys shown of any object
TEXT = 240          # characters shown of a string in a tree
CELL = 120          # characters shown of a spreadsheet cell
COLUMNS = 30        # columns shown of a spreadsheet
DEPTH = 6           # levels shown below a record
PER_RECORD = 200    # values shown per record; a larger record is shown fewer levels deep
FIRST_RECORD = 800  # the first record of each table may show more, so one record shows its real values
DOC_LIST = 100      # documents listed
EXCERPT = 1200      # characters shown of the first document

_lock = threading.Lock()
_cache: dict[tuple, dict[str, Any]] = {}


class Unsafe(UploadError):
    pass


def _inside(root: Path, rel: str) -> Path:
    path = (root / rel).resolve()
    if not path.is_relative_to(root):
        raise Unsafe(f"{rel} lies outside the dataset")
    return path


def _files(root: Path, manifest: Manifest) -> list[tuple[str, Path]]:
    """Every file the manifest uses, each checked to lie inside the bundle."""
    out = [("table", _inside(root, t.path)) for t in manifest.tables]
    for spec in manifest.documents:
        folder = _inside(root, spec.path)
        for file in sorted(folder.glob(spec.pattern)) if folder.is_dir() else []:
            if not file.resolve().is_relative_to(root):
                raise Unsafe(f"a document pattern reaches {file.name}, outside the dataset")
            if file.is_file():
                out.append(("document", file.resolve()))
    return out


def _count(v: Any, depth: int, limit: int, cap: int) -> int:
    """How many nodes `v` becomes when shown `limit` levels deep, stopping once past `cap`."""
    n = 1
    if depth < limit and isinstance(v, (list, tuple, dict)):
        for x in (list(v)[:LIST_ITEMS] if isinstance(v, (list, tuple)) else list(v.values())[:KEYS]):
            n += _count(x, depth + 1, limit, cap - n)
            if n > cap:
                break
    return n


def _node(v: Any, depth: int, limit: int = DEPTH) -> dict[str, Any]:
    if v is None:
        return {"z": None}
    if isinstance(v, bool):
        return {"b": v}
    if isinstance(v, (int, float)):
        return {"n": v}
    if isinstance(v, str):
        return {"s": v[:TEXT] + "…", "cut": len(v)} if len(v) > TEXT else {"s": v}
    if isinstance(v, (list, tuple)):
        if depth >= limit:
            return {"deep": "list", "size": len(v)}
        shown = [_node(x, depth + 1, limit) for x in v[:LIST_ITEMS]]
        return {"l": shown, "more": len(v) - len(shown)}
    if isinstance(v, dict):
        if depth >= limit:
            return {"deep": "object", "size": len(v)}
        items = list(v.items())
        shown = [[str(k), _node(x, depth + 1, limit)] for k, x in items[:KEYS]]
        return {"o": shown, "more": len(items) - len(shown)}
    return {"s": str(v)[:TEXT]}


def _record(r: Any, allowance: int = PER_RECORD) -> dict[str, Any]:
    """One record within its own allowance: as many levels as fit, always at least its fields."""
    limit = DEPTH
    while limit > 1 and _count(r, 0, limit, allowance) > allowance:
        limit -= 1
    return _node(r, 0, limit)


def _cell(v: Any) -> str:
    text = "" if v is None else str(v)
    return text if len(text) <= CELL else text[:CELL] + "…"


def _flat(rows: list[dict[str, Any]]) -> bool:
    return all(not isinstance(v, (dict, list)) for r in rows for v in r.values())


def _table(spec, rows: list[dict[str, Any]]) -> dict[str, Any]:
    first = rows[:RECORDS]
    out: dict[str, Any] = {"id": spec.id, "file": spec.path, "sheet": spec.sheet, "rows": len(rows)}
    if spec.resolved_format() in ("csv", "xlsx") and _flat(first):
        columns: list[str] = []
        for r in first:
            columns += [k for k in r if k not in columns]
        out.update(view="grid", columns=columns[:COLUMNS], more_columns=max(0, len(columns) - COLUMNS),
                   cells=[[_cell(r.get(c)) for c in columns[:COLUMNS]] for r in first])
        out["shown"] = len(first)
        return out
    records = [_record(r, FIRST_RECORD if i == 0 else PER_RECORD) for i, r in enumerate(first)]
    out.update(view="tree", records=records, shown=len(records))
    return out


def _build(root: Path) -> dict[str, Any]:
    root = root.resolve()
    manifest = Manifest.model_validate_json((root / "manifest.json").read_text(encoding="utf-8"))
    files = _files(root, manifest)
    bundle = load_bundle(root)
    by_path = {Path(root / d.path).resolve(): d for d in bundle.documents.values()}
    tables = [_table(t, bundle.tables[t.id]) for t in manifest.tables]
    docs = [(p, by_path[p]) for kind, p in files if kind == "document" and p in by_path]
    rows = {t.id: len(bundle.tables[t.id]) for t in manifest.tables}
    listed: list[dict[str, Any]] = []
    for t in manifest.tables:
        p = _inside(root, t.path)
        listed.append({"path": t.path, "kind": "table", "bytes": p.stat().st_size, "rows": rows[t.id], "table": t.id, "sheet": t.sheet})
    for spec in manifest.documents:
        folder = _inside(root, spec.path)
        mine = [p for p, _ in docs if p.is_relative_to(folder)]
        listed.append({"path": spec.path.rstrip("/") + "/", "kind": "documents", "bytes": sum(p.stat().st_size for p in mine), "count": len(mine)})
    first = None
    if docs:
        p, d = docs[0]
        text = d.text.strip()
        first = {"id": d.id, "path": d.path, "chars": len(text), "excerpt": text[:EXCERPT], "cut": len(text) > EXCERPT}
    return {
        "dataset": manifest.dataset_id,
        "description": manifest.description,
        "license": manifest.license,
        "source_url": manifest.source_url,
        "files": listed,
        "tables": tables,
        "documents": {
            "count": len(docs),
            "bytes": sum(p.stat().st_size for p, _ in docs),
            "items": [{"id": d.id, "path": d.path, "bytes": p.stat().st_size} for p, d in docs[:DOC_LIST]],
            "first": first,
        } if docs else None,
        "limits": {"records": RECORDS, "list_items": LIST_ITEMS, "text": TEXT, "depth": DEPTH, "excerpt": EXCERPT},
    }


def _key(root: Path) -> tuple:
    """Changes whenever a file in the bundle changes, so the cache cannot show stale data."""
    stats = sorted((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file())
    return (str(root.resolve()), tuple(stats))


def cached(root: Path, kind: str, build) -> dict[str, Any]:
    """``build(root)``, computed once per bundle and kept while its files stay the same."""
    key = (kind, *_key(root))
    with _lock:
        hit = _cache.get(key)
    if hit is not None:
        return hit
    out = build(root)
    with _lock:
        if len(_cache) > 40:
            _cache.clear()
        _cache[key] = out
    return out


def preview(root: Path) -> dict[str, Any]:
    return cached(root, "preview", _build)
