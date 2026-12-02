"""A visitor's datasets on disk: one private folder per visitor, one project per dataset.

    data/sessions/<visitor>/<project>/project.json, bundle/, runs/
    data/reviews/<review id>.json          where a reviewer link leads
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from traceforge.ingest import ingest, load_bundle
from traceforge.ingest.card import ReadingCard, build_card, warnings
from traceforge.run.pipeline import Pipeline
from traceforge.run.store import RunStore

from . import config, fieldcheck, jobs, notes

_ID = re.compile(r"^[a-f0-9]{16,32}$")
_REVIEW = re.compile(r"^review-[a-f0-9]{12}$")
_lock = threading.RLock()
_cards: dict[str, tuple[ReadingCard, Any]] = {}


def visitor_of(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()[:32]


class Project:
    def __init__(self, folder: Path):
        self.folder = folder
        self.id = folder.name
        self.bundle = folder / "bundle"
        self.pipeline = Pipeline(RunStore(folder / "runs"))

    @property
    def data(self) -> dict[str, Any]:
        return json.loads((self.folder / "project.json").read_text(encoding="utf-8"))

    def update(self, **changes: Any) -> dict[str, Any]:
        with _lock:
            path = self.folder / "project.json"
            d = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            d.update(changes)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(d), encoding="utf-8")
            tmp.replace(path)
            return d

    @property
    def run(self):
        rid = self.data.get("run_id")
        return self.pipeline.store.load(rid) if rid else None

    @property
    def name(self) -> str:
        return self.data["name"]

    def card(self) -> tuple[ReadingCard, Any]:
        """The Gate 1 card of the current reading, kept while the reading does not change."""
        run = self.run
        key = f"{self.id}:{run.id}:{run.attempt}:{run.review_digest}"
        if key not in _cards:
            from traceforge.ingest.agent import ReadingProposal

            proposal = None
            if self.pipeline.store.has_artifact(run, "reading-proposal"):
                proposal = self.pipeline.store.read_artifact(run, "reading-proposal", ReadingProposal)
            result = ingest(run.bundle_path, run.mapping_edits, strict_edits=False, plan=run.reading_plan)
            bundle = load_bundle(run.bundle_path)
            edits = sum(int(e.detail.get("elements_changed") or 0) for e in run.history if e.kind == "gate1:plan-edit")
            card = build_card(bundle, run.reading_plan, result.dataset, result.findings, proposal, edits=edits)
            card.extra["ignored"] = fieldcheck.check(bundle, run.reading_plan) if run.reading_plan else {}
            if len(_cards) > 60:
                _cards.clear()
            _cards[key] = (card, result)
        return _cards[key]


def visitor_folder(visitor: str) -> Path:
    if not _ID.match(visitor):
        raise KeyError(visitor)
    return config.DATA / "sessions" / visitor


def create(visitor: str, **data: Any) -> Project:
    root = visitor_folder(visitor)
    with _lock:
        kept = [p for p in root.glob("*") if (p / "project.json").exists()] if root.exists() else []
        if len(kept) >= config.MAX_PROJECTS:
            # make room by dropping the oldest that nobody is waiting on
            for p in sorted(kept, key=lambda p: (p / "project.json").stat().st_mtime):
                if not jobs.busy(p.name) and not awaiting(Project(p)):
                    shutil.rmtree(p, ignore_errors=True)
                    break
            else:
                raise jobs.UserFacing(f"You already have {config.MAX_PROJECTS} datasets in progress. Delete one first.")
        folder = root / secrets.token_hex(12)
        folder.mkdir(parents=True)
    project = Project(folder)
    project.update(id=project.id, visitor=visitor, created=time.time(), **data)
    return project


def find(visitor: str, project_id: str) -> Project:
    if not _ID.match(project_id):
        raise KeyError(project_id)
    folder = visitor_folder(visitor) / project_id
    if not (folder / "project.json").is_file():
        raise KeyError(project_id)
    return Project(folder)


def listing(visitor: str) -> list[Project]:
    root = visitor_folder(visitor)
    found = [Project(p) for p in root.glob("*") if (p / "project.json").is_file()] if root.exists() else []
    return sorted(found, key=lambda p: p.data["created"], reverse=True)


def delete(project: Project) -> None:
    job = jobs.get(project.id)
    if job:
        job.cancelled.set()
    for path in (config.DATA / "reviews").glob("*.json"):
        if json.loads(path.read_text())["project"] == project.id:
            path.unlink(missing_ok=True)
    shutil.rmtree(project.folder, ignore_errors=True)


def awaiting(project: Project) -> bool:
    try:
        run = project.run
    except Exception:  # noqa: BLE001 - a half-written project is not awaiting anyone
        return False
    return run is not None and any(r.status == "open" and r.route.value == "designated-reviewer" for r in run.reviews.values())


def link_review(review_id: str, project: Project) -> None:
    folder = config.DATA / "reviews"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{review_id}.json").write_text(json.dumps({"visitor": project.data["visitor"], "project": project.id}))


def find_review(review_id: str) -> Project:
    path = config.DATA / "reviews" / f"{review_id}.json"
    if not _REVIEW.match(review_id) or not path.is_file():
        raise KeyError(review_id)
    d = json.loads(path.read_text())
    return find(d["visitor"], d["project"])


def sweep() -> None:
    """Delete what is past its keeping time. A project with an open reviewer link stays 14 days."""
    root = config.DATA / "sessions"
    for path in root.glob("*/*/project.json") if root.exists() else []:
        try:
            project = Project(path.parent)
            age_h = (time.time() - project.data["created"]) / 3600
            keep = config.REVIEW_DAYS * 24 if awaiting(project) else config.KEEP_HOURS
            if age_h > keep and not jobs.busy(project.id):
                delete(project)
        except Exception as exc:  # noqa: BLE001 - one bad folder must not stop the sweep
            print("sweep:", type(exc).__name__, flush=True)


def card_view(card: ReadingCard) -> dict[str, Any]:
    m = card.merge
    return {
        "summary": card.summary,
        "status": card.status,
        "context": card.context,
        "context_use": card.context_use,
        "choices": [{"name": a, "value": b} for a, b in card.choices],
        "rules": [{"kind": r.kind, "number": r.number, "reads": r.reads, "example": r.example, "location": r.location, "facts": r.facts} for r in card.rules],
        "confirm": card.confirm,
        "flags": card.flags,
        "warnings": warnings(card),
        "merge": {"key": m.key, "records": m.records, "now": m.episodes_now, "after": m.episodes_after, "errors": m.errors_after, "evidence": m.evidence} if m else None,
        "not_read": [{"field": f, "reason": r, "data": card.extra.get("ignored", {}).get(f)} for f, r in card.not_read[:80]],
        "findings": [notes.view(s, c, n, msg) for s, c, n, msg in card.findings],
        "edits": card.edits,
    }
