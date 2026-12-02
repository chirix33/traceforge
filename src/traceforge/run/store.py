"""File-backed run storage.

    <root>/<run id>/run.json               current state + full event history
    <root>/<run id>/attempt-<n>/<name>.json artifacts of each data attempt
                                            (ingest, gate1, report, gate2)

Earlier attempts are never overwritten, so the audit trail survives revisions.
A commit writes its artifacts and then run.json under a lock, and refuses if
the run was saved by someone else since it was loaded.
"""

from __future__ import annotations

import os
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from traceforge.fsutil import retry_while_busy as _retry_while_busy
from traceforge.run.models import Run

M = TypeVar("M", bound=BaseModel)
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_ARTIFACT = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
LOCK_TIMEOUT_S = 10.0


class RunNotFound(KeyError):
    pass


class ConcurrentUpdate(RuntimeError):
    """The run changed on disk after it was loaded; reload and retry."""


class RunStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def create(self, run: Run, artifacts: dict[str, BaseModel]) -> Run:
        folder = self._folder(run.id)
        folder.mkdir(parents=True, exist_ok=False)
        return self._write(run, artifacts, expect_revision=None)

    def load(self, run_id: str) -> Run:
        path = self._folder(run_id) / "run.json"
        if not path.is_file():
            raise RunNotFound(run_id)
        return Run.model_validate_json(path.read_text(encoding="utf-8"))

    def commit(self, run: Run, artifacts: dict[str, BaseModel] | None = None) -> Run:
        """Save ``run`` (loaded at revision ``run.revision``) and its new artifacts."""
        return self._write(run, artifacts or {}, expect_revision=run.revision)

    def read_artifact(self, run: Run, name: str, model: type[M], attempt: int | None = None) -> M:
        path = self._artifact_path(run.id, attempt or run.attempt, name)
        if not path.is_file():
            raise FileNotFoundError(f"run {run.id} attempt {attempt or run.attempt} has no {name} record")
        return model.model_validate_json(path.read_text(encoding="utf-8"))

    def has_artifact(self, run: Run, name: str) -> bool:
        return self._artifact_path(run.id, run.attempt, name).is_file()

    def list(self) -> list[Run]:
        if not self.root.is_dir():
            return []
        runs = [self.load(p.name) for p in self.root.iterdir() if (p / "run.json").is_file()]
        return sorted(runs, key=lambda r: r.created_at)

    # ------------------------------------------------------------------ internals

    def _folder(self, run_id: str) -> Path:
        if not _RUN_ID.match(run_id):
            raise RunNotFound(f"invalid run id {run_id!r}")
        return self.root / run_id

    def _artifact_path(self, run_id: str, attempt: int, name: str) -> Path:
        if not _ARTIFACT.match(name):
            raise ValueError(f"invalid artifact name {name!r}")
        return self._folder(run_id) / f"attempt-{attempt}" / f"{name}.json"

    def _write(self, run: Run, artifacts: dict[str, BaseModel], expect_revision: int | None) -> Run:
        folder = self._folder(run.id)
        with _lock(folder / ".lock"):
            run_path = folder / "run.json"
            if expect_revision is not None:
                on_disk = Run.model_validate_json(run_path.read_text(encoding="utf-8")).revision
                if on_disk != expect_revision:
                    raise ConcurrentUpdate(
                        f"run {run.id} was updated elsewhere (revision {on_disk}, loaded {expect_revision})"
                    )
            for name, model in artifacts.items():
                path = self._artifact_path(run.id, run.attempt, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                _atomic_write(path, model.model_dump_json(indent=2))
            saved = run.model_copy(update={"revision": run.revision + 1 if expect_revision is not None else 0})
            _atomic_write(run_path, saved.model_dump_json(indent=2))
            return saved


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    _retry_while_busy(lambda: os.replace(tmp, path))


@contextmanager
def _lock(path: Path):
    deadline = time.monotonic() + LOCK_TIMEOUT_S
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        # PermissionError: on Windows, a lock file whose deletion is still pending
        except (FileExistsError, PermissionError):
            if time.monotonic() > deadline:
                raise ConcurrentUpdate(f"could not lock {path.parent.name} within {LOCK_TIMEOUT_S:g} s") from None
            time.sleep(0.02)
    try:
        yield
    finally:
        os.close(fd)
        _retry_while_busy(lambda: os.unlink(path))
