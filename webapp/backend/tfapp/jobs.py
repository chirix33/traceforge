"""Background work, one job per project, with a log the page reads while it runs."""

from __future__ import annotations

import json
import re
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from pydantic import ValidationError
from traceforge.describe import LLMError
from traceforge.ingest import EditError, IngestError
from traceforge.ingest.agent import ConsentRequired as ReadConsent
from traceforge.ingest.agent import CostBoundExceeded
from traceforge.run.gates import GateError
from traceforge.run.pipeline import ApprovalStale, ConsentRequired, DataChanged, DescribeInterrupted, InvalidTransition, LinkInterrupted

from . import config

_pool = ThreadPoolExecutor(max_workers=config.WORKERS, thread_name_prefix="job")
_jobs: dict[str, "Job"] = {}
_lock = threading.Lock()

PROVIDER = (DescribeInterrupted, LinkInterrupted, LLMError)
KNOWN = (EditError, IngestError, ReadConsent, CostBoundExceeded, GateError, ApprovalStale, ConsentRequired, DataChanged, InvalidTransition)


class Stopped(Exception):
    pass


class UserFacing(Exception):
    """A problem to show as written."""


def plain(exc: BaseException) -> str:
    """What a visitor may read: known refusals as written, provider failures without detail, else a general line."""
    if isinstance(exc, PROVIDER) and "cost cap" in str(exc):
        m = re.search(r"cost cap of \$([\d.]+)", str(exc))  # the run's own cap: an admin run has a higher one
        cap = float(m.group(1)) if m else config.RUN_CAP_USD
        return f"This model reached its ${cap:.0f} limit on this dataset, so nothing more was sent. Use TraceForge's own wording, or another model."
    if isinstance(exc, PROVIDER):
        return "The model provider could not complete the request. Try again, switch model, or replay a recorded run."
    if isinstance(exc, (UserFacing, *KNOWN)):
        text = str(exc)
        return text if str(config.DATA) not in text and str(config.WEBAPP) not in text else "The data could not be read."
    if isinstance(exc, ValidationError):
        return "The plan or form does not have the expected shape."
    return "Something went wrong on our side. Try this step again."


class Job:
    def __init__(self, project: str, kind: str):
        self.project, self.kind = project, kind
        self.status = "running"
        self.error: str | None = None
        self.events: list[dict[str, Any]] = []
        self.started = time.time()
        self.cancelled = threading.Event()
        self.skipped = threading.Event()
        self._elock = threading.Lock()

    def emit(self, kind: str, **data: Any) -> None:
        with self._elock:
            self.events.append({"n": len(self.events) + 1, "t": round(time.time() - self.started, 1), "kind": kind, **data})

    def pause(self, seconds: float) -> None:
        end = time.time() + seconds
        while time.time() < end:
            self.check()
            if self.skipped.is_set():
                return
            time.sleep(0.05)

    def check(self) -> None:
        if self.cancelled.is_set():
            raise Stopped

    def view(self, since: int = 0) -> dict[str, Any]:
        with self._elock:
            return {"kind": self.kind, "status": self.status, "error": self.error, "started": self.started,
                    "elapsed": round(time.time() - self.started, 1), "events": self.events[max(0, since):]}


def get(project: str) -> Job | None:
    return _jobs.get(project)


def busy(project: str) -> bool:
    job = _jobs.get(project)
    return job is not None and job.status == "running"


def start(project: str, kind: str, work: Callable[[Job], None]) -> Job:
    with _lock:
        if busy(project):
            raise UserFacing("Another step of this dataset is still running.")
        if sum(j.status == "running" for j in _jobs.values()) >= config.WORKERS * 3:
            raise UserFacing("The demo is busy. Please try again in a minute.")
        if len(_jobs) > 500:
            for key in [k for k, j in _jobs.items() if j.status != "running"][:250]:
                del _jobs[key]
        job = Job(project, kind)
        _jobs[project] = job

    def run() -> None:
        try:
            job.check()
            work(job)
            job.status = "done"
        except BaseException as exc:  # noqa: BLE001 - reported to the page and the log
            if isinstance(exc, Stopped) or job.cancelled.is_set():
                job.error, job.status = "Stopped.", "stopped"
                return
            if isinstance(exc, (UserFacing, *KNOWN, *PROVIDER)):
                print(f"job {kind}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
            else:
                traceback.print_exc()
            job.error, job.status = plain(exc), "failed"

    _pool.submit(run)
    return job


class Watched:
    """Wraps a model client to show each step as it happens. Changes nothing that is sent or received."""

    def __init__(self, inner: Any, job: Job, on_usage: Callable[[Any], None] | None = None):
        self.inner, self.job, self.on_usage = inner, job, on_usage
        self.provider, self.model = inner.provider, inner.model
        self.leaves_machine = getattr(inner, "leaves_machine", True)
        self.seen, self.calls = 0, 0

    def complete(self, request: Any) -> Any:
        self.job.check()
        self.calls += 1
        try:
            steps = json.loads(request.user).get("steps_so_far") or []
        except (ValueError, AttributeError):
            steps = []
        for s in steps[self.seen :]:
            self.job.emit("result", step=s["number"], tool=s["tool"], text=(s.get("observation") or "")[:1500])
        self.seen = max(self.seen, len(steps))
        self.job.emit("thinking", call=self.calls)
        response = self.inner.complete(request)
        if self.on_usage:
            self.on_usage(response)
        try:
            reply = json.loads(response.text or "")
        except ValueError:
            reply = None
        if isinstance(reply, dict) and "reason" in reply and "tool" in reply:
            tool = str(reply["tool"])[:40]
            self.job.emit("step", step=len(steps) + 1, tool=tool, reason=str(reply["reason"])[:1200],
                          argument=None if tool in ("try_plan", "finish") else (str(reply.get("argument") or "")[:200] or None))
        else:
            self.job.emit("call", call=self.calls)
        self.job.check()
        return response
