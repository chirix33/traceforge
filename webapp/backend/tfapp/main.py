"""The TraceForge demo's web service. All decisions are made by the TraceForge library; this only wires them to the page."""

from __future__ import annotations

import io
import json
import re
import secrets
import shutil
import threading
import time
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, File, Form, Header, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, ValidationError
from traceforge.describe import DescribeOptions, make_client
from traceforge.ingest import ReadingPlan, load_bundle
from traceforge.ingest.agent import ReadingOptions, ReadingProposal, make_reading_client, propose
from traceforge.items import ItemOptions
from traceforge.link import WORD_MATCH, LinkOptions
from traceforge.review import ReviewOptions, Route
from traceforge.review.models import ATTESTATION, Judgment
from traceforge.review.render import _Names
from traceforge.review.rubric import CATEGORIES, FAMILY_NOTES, INSTRUCTIONS
from traceforge.run.gates import GateError, weaknesses
from traceforge.run.models import Gate1Request, Gate2Request, Gate3Request, PlanEditRequest
from traceforge.run.pipeline import ConsentRequired, InvalidTransition

from . import admin, budget, config, jobs, mail
from . import projects as P
from .jobs import Job, UserFacing, Watched
from .packet_page import packet_page
from .sizing import measure
from . import evidence, mapview, planedit, sealview
from .modelview import model_view
from .preview import preview
from .uploads import UploadError, build_bundle, safe_name

STAMP = config.check_core()
SAMPLES: list[dict[str, Any]] = json.loads((config.SAMPLES / "samples.json").read_text(encoding="utf-8"))
DOMAINS = {"physics", "cybersecurity", "health", "robotics", "other"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    config.DATA.mkdir(parents=True, exist_ok=True)
    missing = config.email_missing()
    print(f"email: off, missing {', '.join(missing)}" if missing else "email: on", flush=True)

    def loop() -> None:
        while True:
            P.sweep()
            time.sleep(1800)

    threading.Thread(target=loop, daemon=True, name="sweep").start()
    yield


app = FastAPI(title="TraceForge demo", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


# ---------------------------------------------------------------- requests, sessions, errors


@app.middleware("http")
async def guard(request: Request, call_next):
    """Same-site writes only, a size ceiling before anything is read, and security headers."""
    if request.method in ("POST", "DELETE"):
        origin = request.headers.get("origin")
        hosts = {request.headers.get("host", ""), request.headers.get("x-forwarded-host", "") if config.TRUST_PROXY else ""}
        if config.PUBLIC_URL:
            hosts.add(config.PUBLIC_URL.split("://")[-1])
        if origin and origin.split("://")[-1] not in hosts and not origin.startswith(("http://localhost:", "http://127.0.0.1:")):
            return JSONResponse({"problems": ["This request came from another site."]}, 403)
        length = request.headers.get("content-length")
        if length is None and request.headers.get("transfer-encoding"):
            return JSONResponse({"problems": ["The upload must state its size."]}, 411)
        ceiling = config.MAX_UPLOAD + config.MB if request.url.path == "/api/projects" else 2 * config.MB
        if length and (not length.isdigit() or int(length) > ceiling):
            return JSONResponse({"problems": [f"That is too large. The limit is {config.MAX_UPLOAD // config.MB} MB."]}, 413)
    response = await call_next(request)
    h = response.headers
    h["X-Content-Type-Options"] = "nosniff"
    h["Referrer-Policy"] = "no-referrer"
    h.setdefault("X-Frame-Options", "SAMEORIGIN")
    h.setdefault("Content-Security-Policy",
                 "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; font-src 'self' data:; "
                 "script-src 'self'; connect-src 'self'; frame-src 'self' blob:; frame-ancestors 'self'; base-uri 'none'; form-action 'self'")
    if request.url.path.startswith("/api/"):
        h["Cache-Control"] = "no-store"
    return response


class Who(BaseModel):
    visitor: str
    address: str
    admin: bool = False  # from the server's own record of this visitor, never from the request

    @property
    def run_cap(self) -> float:
        return config.ADMIN_RUN_CAP_USD if self.admin else config.RUN_CAP_USD


def address_of(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if config.TRUST_PROXY and forwarded:
        return forwarded.split(",")[-1].strip()[:64]
    return request.client.host if request.client else "unknown"


def who(request: Request, response: Response) -> Who:
    token = request.cookies.get("tf_session") or ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{40,64}", token):
        token = secrets.token_urlsafe(32)
        response.set_cookie("tf_session", token, max_age=config.REVIEW_DAYS * 86400, httponly=True, samesite="lax", secure=config.SECURE_COOKIE, path="/")
    address = address_of(request)
    budget.throttle("any", address, 900, 60)
    visitor = P.visitor_of(token)
    return Who(visitor=visitor, address=address, admin=admin.until(visitor) is not None)


def problems(status: int, *lines: str) -> JSONResponse:
    return JSONResponse({"problems": [x[:1200] for x in lines]}, status)


@app.exception_handler(GateError)
async def _gate(_: Request, exc: GateError):
    return problems(409, *exc.problems)


@app.exception_handler(KeyError)
async def _missing(_: Request, exc: KeyError):
    return problems(404, "That dataset or review is not here. It may have been deleted after its keeping time.")


@app.exception_handler(ValidationError)
async def _invalid(_: Request, exc: ValidationError):
    return problems(422, *[f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:6]])


@app.exception_handler(Exception)
async def _any(_: Request, exc: Exception):
    return problems(500, jobs.plain(exc))


for _kind in (UserFacing, UploadError, *jobs.KNOWN[1:]):
    @app.exception_handler(_kind)
    async def _refused(_: Request, exc: Exception):
        return problems(409, str(exc) if isinstance(exc, UploadError) else jobs.plain(exc))
app.exception_handler(GateError)(_gate)


def project_of(project_id: str, me: Who = Depends(who)) -> P.Project:
    return P.find(me.visitor, project_id)


def idle(project: P.Project) -> P.Project:
    if jobs.busy(project.id):
        raise UserFacing("Another step of this dataset is still running.")
    return project


def sample_of(sample_id: str | None) -> dict[str, Any] | None:
    return next((s for s in SAMPLES if s["id"] == sample_id), None)


# ---------------------------------------------------------------- the shared facts


@app.get("/api/health")
def health(me: Who = Depends(who)):
    return {
        "stamp": STAMP,
        "providers": [
            {"id": k, "label": v["label"], "host": v["host"], "model": v["model"], "available": config.available(k), "left": budget.left(k, me.visitor, me.admin)}
            for k, v in config.PROVIDERS.items()
        ],
        "email": config.email_ready(),
        "limits": {"upload_mb": config.MAX_UPLOAD // config.MB, "live_episodes": config.LIVE_EPISODES, "keep_hours": config.KEEP_HOURS,
                   "review_days": config.REVIEW_DAYS, "run_cap_usd": me.run_cap},
        "admin": {"available": bool(config.HOST_CODE), "until": admin.until(me.visitor), "hours": config.ADMIN_HOURS,
                  "run_cap_usd": config.ADMIN_RUN_CAP_USD, "daily_usd": config.ADMIN_DAILY_USD},
        "attestation": ATTESTATION,
    }


class AdminBody(BaseModel):
    password: str = Field(max_length=200)


@app.post("/api/admin")
def admin_on(body: AdminBody, me: Who = Depends(who)):
    """The admin password marks this visitor as admin, on the server, for a few hours."""
    return {"until": admin.grant(me.visitor, me.address, body.password)}


@app.delete("/api/admin")
def admin_off(me: Who = Depends(who)):
    admin.revoke(me.visitor)
    return {"until": None}


@app.get("/api/samples")
def samples(_: Who = Depends(who)):
    return SAMPLES


def is_current(run, item_set: str, digest: str) -> bool:
    """Whether a review or package is of the run's newest item set, as that set stands now."""
    newest = next(reversed(run.item_sets), None)
    return item_set == newest and run.item_sets.get(newest) == digest


def view(project: P.Project) -> dict[str, Any]:
    d, run = project.data, project.run
    job = jobs.get(project.id)
    out: dict[str, Any] = {
        "id": project.id, "name": d["name"], "domain": d["domain"], "source": d["source"], "sample": sample_of(d.get("sample")),
        "created": d["created"], "shape": d.get("shape"), "reading": d.get("reading"), "stamp": STAMP,
        "job": {"kind": job.kind, "status": job.status, "error": job.error} if job else None, "state": run.state.value if run else None,
        "interrupted": bool(d.get("pending")) and not jobs.busy(project.id) and job is None,
    }
    if run:
        out["attempt"] = run.attempt
        out["review_digest"], out["mapping_digest"] = run.review_digest, run.mapping_digest
        out["history"] = [{"at": e.at.isoformat(), "kind": e.kind, "by": e.actor, "code": e.code} for e in run.history]
        out["items_id"] = next(reversed(run.item_sets), None) if run.item_sets else None
        out["open_review"] = next((k for k, r in run.reviews.items() if r.status == "open"), None)
        # "current": about the newest item set as it stands, so an earlier set's review or package is not taken for this one's
        out["reviews"] = {k: {"route": r.route.value, "status": r.status, "outcome": r.outcome, "families": r.families,
                              "item_set": r.item_set, "current": is_current(run, r.item_set, r.item_set_digest)} for k, r in run.reviews.items()}
        out["packages"] = {k: {"status": r.status, "items": r.items, "item_set": r.item_set,
                               "current": is_current(run, r.item_set, r.item_set_digest)} for k, r in run.packages.items()}
    return out


# ---------------------------------------------------------------- step 1: the dataset


@app.get("/api/projects")
def list_projects(me: Who = Depends(who)):
    return [{k: v for k, v in view(p).items() if k in ("id", "name", "domain", "source", "created", "state")} for p in P.listing(me.visitor)]


def describe_shape(bundle: Path) -> dict[str, Any]:
    b = load_bundle(bundle)
    return {"tables": [{"id": t.id, "file": t.path, "rows": len(b.tables[t.id])} for t in b.manifest.tables], "documents": len(b.documents)}


@app.post("/api/projects")
def upload(
    files: list[UploadFile] = File(...),
    name: str = Form(..., max_length=80),
    domain: str = Form(...),
    description: str = Form("", max_length=4000),
    license: str = Form("", max_length=300),
    me: Who = Depends(who),
):
    budget.throttle("upload", me.address, 20, 3600)
    if domain not in DOMAINS:
        raise UploadError("Choose a domain from the list.")
    if not name.strip():
        raise UploadError("Give the dataset a name.")
    if len(files) > 40:
        raise UploadError("Upload at most 40 files, or one zip.")
    project = P.create(me.visitor, name=name.strip(), domain=domain, source="upload", sample=None)
    try:
        incoming = project.folder / "incoming"
        incoming.mkdir()
        total, stored = 0, []
        for f in files:
            target = incoming / safe_name(f.filename or "file")
            if target.exists():
                raise UploadError(f"Two files are named {target.name}.")
            with target.open("wb") as out:
                while chunk := f.file.read(1 << 18):
                    total += len(chunk)
                    if total > config.MAX_UPLOAD:
                        raise UploadError(f"That is too large. The limit is {config.MAX_UPLOAD // config.MB} MB.")
                    out.write(chunk)
            stored.append(target)
        build_bundle(stored, project.bundle, name=name, domain=domain, description=description.strip() or None, license_=license.strip() or None)
        try:
            shape = describe_shape(project.bundle)
        except RecursionError as exc:
            raise UploadError("The data is nested too deeply to read.") from exc
        except Exception as exc:
            raise UploadError(jobs.plain(exc) if isinstance(exc, jobs.KNOWN) else "The files could not be read as tables.") from exc
        if not any(t["rows"] for t in shape["tables"]):
            raise UploadError("The tables are empty.")
        project.update(shape=shape)
        shutil.rmtree(incoming, ignore_errors=True)
    except BaseException:
        shutil.rmtree(project.folder, ignore_errors=True)
        raise
    return view(project)


class SampleChoice(BaseModel):
    id: str


@app.post("/api/projects/sample")
def use_sample(body: SampleChoice, me: Who = Depends(who)):
    budget.throttle("sample", me.address, 120, 3600)
    s = sample_of(body.id)
    if s is None:
        raise KeyError(body.id)
    project = P.create(me.visitor, name=s["title"], domain=s["domain"], source="sample", sample=s["id"])
    shutil.copytree(config.SAMPLES / s["id"] / "bundle", project.bundle)
    project.update(shape=describe_shape(project.bundle))
    return view(project)


@app.get("/api/samples/{sample_id}/preview")
def sample_preview(sample_id: str, _: Who = Depends(who)):
    if sample_of(sample_id) is None:
        raise KeyError(sample_id)
    return preview(config.SAMPLES / sample_id / "bundle")


@app.get("/api/projects/{project_id}/preview")
def project_preview(project: P.Project = Depends(project_of)):
    return preview(project.bundle)


@app.get("/api/samples/{sample_id}/model-view")
def sample_model_view(sample_id: str, _: Who = Depends(who)):
    if sample_of(sample_id) is None:
        raise KeyError(sample_id)
    return model_view(config.SAMPLES / sample_id / "bundle")


@app.get("/api/projects/{project_id}/model-view")
def project_model_view(project: P.Project = Depends(project_of)):
    return model_view(project.bundle)


@app.get("/api/projects/{project_id}")
def one(project: P.Project = Depends(project_of)):
    return view(project)


@app.delete("/api/projects/{project_id}")
def remove(project: P.Project = Depends(project_of)):
    P.delete(project)
    return {"ok": True}


# ---------------------------------------------------------------- jobs


@app.get("/api/projects/{project_id}/job")
def job_log(since: int = 0, project: P.Project = Depends(project_of)):
    job = jobs.get(project.id)
    return job.view(since) if job else None


@app.post("/api/projects/{project_id}/job/{action}")
def job_action(action: Literal["cancel", "skip"], project: P.Project = Depends(project_of)):
    job = jobs.get(project.id)
    if job:
        (job.cancelled if action == "cancel" else job.skipped).set()
    return {"ok": True}


# ---------------------------------------------------------------- steps 2 and 3: model, consent, reading


class ReadRequest(BaseModel):
    mode: Literal["live", "replay"]
    by: str = Field(min_length=1, max_length=80)
    provider: str | None = None
    tier: Literal["shapes", "samples"] = "shapes"
    consent: bool = False
    use_context: bool = True


def provider_of(name: str | None) -> dict[str, Any]:
    if name not in config.PROVIDERS or not config.available(name):
        raise UserFacing("That model is not available on this server.")
    return config.PROVIDERS[name]


def open_run(project: P.Project, proposal: ReadingProposal, actor: str) -> None:
    run = project.pipeline.start(project.bundle, actor, plan=proposal.plan, proposal=proposal)
    project.update(run_id=run.id, pending=None)


@app.post("/api/projects/{project_id}/read")
def read(body: ReadRequest, project: P.Project = Depends(project_of), me: Who = Depends(who)):
    idle(project)
    if project.run is not None:
        raise UserFacing("This dataset already has a reading. Start again to read it with another model.")
    by = body.by.strip()
    if not by:
        raise UserFacing("Enter your name.")

    if body.mode == "replay":
        s = sample_of(project.data.get("sample"))
        if s is None:
            raise UserFacing("Only the prepared datasets have a recorded reading.")
        proposal = ReadingProposal.model_validate_json((config.SAMPLES / s["id"] / "proposal.json").read_text(encoding="utf-8"))
        project.update(reading={"mode": "replay", "model": proposal.options.model, "host": config.PROVIDERS["openai"]["host"], "tier": proposal.tier,
                                "recorded": proposal.started_at.isoformat(), "seconds": proposal.wall_s, "usd": proposal.usage.usd,
                                "stamp": f"{proposal.traceforge_version}+{(proposal.code_sha256 or '')[:12]}"}, pending="read")

        def work(job: Job) -> None:
            for step in proposal.steps:
                job.emit("thinking", call=step.number)
                job.pause(1.1)
                job.emit("step", step=step.number, tool=step.tool, reason=step.reason,
                         argument=None if step.tool in ("try_plan", "finish") else step.argument)
                job.pause(0.7)
                if step.observation:
                    job.emit("result", step=step.number, tool=step.tool, text=step.observation[:1500])
            job.emit("thinking", call=0, phase="reading")
            # The receipt belongs to the data it was made on; a smaller copy gets the plan without it.
            if load_bundle(project.bundle).digest == proposal.bundle_digest:
                open_run(project, proposal, by)
            else:
                run = project.pipeline.start(project.bundle, by, plan=proposal.plan)
                project.update(run_id=run.id, pending=None)

        jobs.start(project.id, "read", work)
        return view(project)

    spec = provider_of(body.provider)
    if body.provider != "local" and not body.consent:
        raise ConsentRequired("Agree to what will be sent before a model reads the data.")
    options = ReadingOptions(provider=body.provider, model=spec["model"], effort=spec["effort"], thinking=spec["thinking"], tier=body.tier,
                             base_url=config.LOCAL_URL if body.provider == "local" else None, cost_cap_usd=me.run_cap, timeout_s=240)
    budget.begin(body.provider, me.visitor, me.address, project.id, me.run_cap if body.provider == "openai" else 0.0, admin=me.admin)
    project.update(reading={"mode": "live", "model": spec["model"], "host": spec["host"], "tier": body.tier}, pending="read")

    def live(job: Job) -> None:
        try:
            bundle = load_bundle(project.bundle)
            client = Watched(make_reading_client(options), job, lambda r: budget.spend(body.provider, spec["model"], project.id, r))
            proposal = propose(bundle, options, consent_by=by, use_context=body.use_context, client=client)
            job.check()
            reading = {**project.data["reading"], "seconds": proposal.wall_s, "usd": proposal.usage.usd, "sent_chars": proposal.request_chars}
            project.update(reading=reading)
            if proposal.plan is None:
                raise UserFacing("The model could not find a workable reading plan. Try another model, or let it see example values.")
            job.emit("thinking", call=0, phase="reading")
            open_run(project, proposal, by)
        finally:
            budget.end(project.id)

    try:
        jobs.start(project.id, "read", live)
    except BaseException:
        budget.end(project.id)
        raise
    return view(project)


@app.post("/api/projects/{project_id}/restart")
def restart(project: P.Project = Depends(project_of)):
    """Read the same data again. The earlier run stays on record in the project's folder."""
    idle(project)
    project.update(run_id=None, reading=None, pending=None)
    return view(project)


# ---------------------------------------------------------------- step 4: Gate 1


@app.get("/api/projects/{project_id}/card")
def card(project: P.Project = Depends(project_of)):
    c, result = project.card()
    run = project.run
    s = sample_of(project.data.get("sample"))
    correction = None
    if s and (config.SAMPLES / s["id"] / "correction.json").exists() and not any(e.kind == "gate1:plan-edit" for e in run.history):
        correction = s.get("correction")
    return {**P.card_view(c), "ok": result.ok, "errors": sum(f["count"] for f in P.card_view(c)["findings"] if f["severity"] == "error"),
            "episodes": len(result.dataset.episodes), "review_digest": run.review_digest, "mapping_digest": run.mapping_digest,
            "plan": run.reading_plan.model_dump(mode="json", exclude_defaults=True), "correction": correction,
            "has_text": any(e.source_ids for e in result.dataset.episodes) and bool((project.data.get("shape") or {}).get("documents"))}


def _reading(project: P.Project):
    run = project.run
    if run is None or run.reading_plan is None:
        raise UserFacing("There is no reading to show yet.")
    card, result = project.card()
    return run, card, result


@app.get("/api/projects/{project_id}/map")
def reading_map(project: P.Project = Depends(project_of)):
    """The reading as a tree. Read-only: nothing here changes the plan."""
    run, card, result = _reading(project)
    key = f"{project.id}:{run.id}:{run.attempt}:{run.review_digest}"
    return mapview.cached(key, lambda: mapview.build(card, result.dataset, run.reading_plan))


@app.get("/api/projects/{project_id}/map/episode")
def reading_map_episode(id: str, project: P.Project = Depends(project_of)):
    _, _, result = _reading(project)
    return mapview.episode(result.dataset, id)


@app.get("/api/projects/{project_id}/map/episodes")
def reading_map_find(find: str = "", project: P.Project = Depends(project_of)):
    _, _, result = _reading(project)
    return mapview.find(result.dataset, find[:200])


class PlanCheck(BaseModel):
    plan: dict[str, Any]


@app.get("/api/projects/{project_id}/plan/fields")
def plan_fields(project: P.Project = Depends(project_of)):
    """The dataset's field paths, for the plan editor's pickers."""
    run, _, _ = _reading(project)
    return planedit.fields(run.bundle_path, run.source_digest)


@app.post("/api/projects/{project_id}/plan/check")
def plan_check(body: PlanCheck, project: P.Project = Depends(project_of), me: Who = Depends(who)):
    """Read the data with an edited plan, beside the current reading. Records nothing."""
    budget.throttle("plan-check", me.address, 240, 3600)
    run, _, result = _reading(project)
    return planedit.check(run, result, body.plan)


class PlanChange(BaseModel):
    kind: Literal["merge", "correction", "plan"]
    by: str = Field(min_length=1, max_length=80)
    note: str | None = Field(None, max_length=1000)
    plan: dict[str, Any] | None = None
    mapping_digest: str


@app.post("/api/projects/{project_id}/plan")
def change_plan(body: PlanChange, project: P.Project = Depends(project_of)):
    idle(project)
    run = project.run
    if body.kind == "merge":
        c, _ = project.card()
        if c.merge is None:
            raise UserFacing("There is no grouping suggestion for this reading.")
        plan = c.merge.plan
    elif body.kind == "correction":
        s = sample_of(project.data.get("sample"))
        path = config.SAMPLES / s["id"] / "correction.json" if s else None
        if path is None or not path.exists():
            raise UserFacing("This dataset has no recorded correction.")
        plan = ReadingPlan.model_validate_json(path.read_text(encoding="utf-8"))
    else:
        plan = ReadingPlan.model_validate(body.plan)
    note = body.note or {"merge": "Applied the grouping suggestion", "correction": "Applied the evaluation's recorded correction"}.get(body.kind)
    project.pipeline.edit_plan(run.id, PlanEditRequest(decided_by=body.by, note=note, plan=plan, base_mapping_digest=body.mapping_digest))
    return view(project)


class Gate1Body(BaseModel):
    by: str = Field(min_length=1, max_length=80)
    note: str | None = Field(None, max_length=1000)
    review_digest: str
    link: bool = False


@app.post("/api/projects/{project_id}/gate1")
def gate1(body: Gate1Body, project: P.Project = Depends(project_of)):
    idle(project)
    run = project.pipeline.gate1(project.run.id, Gate1Request(action="approve", decided_by=body.by, note=body.note, review_digest=body.review_digest))
    start_report(project, body.by, body.link)
    return {**view(project), "state": run.state.value}


def start_report(project: P.Project, by: str, link: bool) -> None:
    rid = project.run.id
    project.update(pending="report")

    def work(job: Job) -> None:
        if link:
            job.emit("phase", name="link")
            project.pipeline.link(rid, LinkOptions(provider=WORD_MATCH, model=WORD_MATCH), actor=by)
        job.check()
        job.emit("phase", name="check")
        project.pipeline.build_report(rid)
        project.update(pending=None)

    jobs.start(project.id, "report", work)


class Named(BaseModel):
    by: str = Field(min_length=1, max_length=80)
    link: bool = False


@app.post("/api/projects/{project_id}/report")
def retry_report(body: Named, project: P.Project = Depends(project_of)):
    start_report(idle(project), body.by, body.link)
    return view(project)


# ---------------------------------------------------------------- step 5: Gate 2


@app.get("/api/projects/{project_id}/report")
def report(project: P.Project = Depends(project_of)):
    rep, digest = project.pipeline.report(project.run.id)
    return {
        "digest": digest, "episodes": rep.total_episodes, "alternatives": rep.reserved_alternatives,
        "families": [
            {"family": v.family.value, "status": v.status.value, "eligible": v.eligible_episodes, "total": v.total_episodes, "summary": v.summary,
             "caveats": v.caveats, "unlock": v.unlock,
             "weaknesses": [{"id": w.id, "text": w.description, "example": w.example_failure} for w in weaknesses(v)] if v.status.value != "not_supported" else [],
             "requirements": [{"id": r.id, "kind": r.kind.value, "text": r.description, "passed": r.passed, "of": r.evaluated, "example": r.example_failure} for r in v.requirements]}
            for v in rep.families
        ],
    }


@app.get("/api/projects/{project_id}/evidence/{family}")
def family_evidence(family: str, project: P.Project = Depends(project_of)):
    """Which parts of the dataset support a question family. Read-only."""
    return evidence.overview(project, family)


@app.get("/api/projects/{project_id}/evidence/{family}/episodes")
def family_evidence_find(family: str, find: str = "", project: P.Project = Depends(project_of)):
    return evidence.find(project, family, find)


@app.get("/api/projects/{project_id}/evidence/{family}/episode")
def family_evidence_episode(family: str, id: str, project: P.Project = Depends(project_of)):
    return evidence.episode(project, family, id)


class Gate2Body(BaseModel):
    by: str = Field(min_length=1, max_length=80)
    note: str | None = Field(None, max_length=1000)
    digest: str
    families: list[dict[str, Any]]


@app.post("/api/projects/{project_id}/gate2")
def gate2(body: Gate2Body, project: P.Project = Depends(project_of)):
    idle(project)
    request = Gate2Request(action="approve", decided_by=body.by, note=body.note, report_digest=body.digest, families=body.families)
    project.pipeline.gate2(project.run.id, request)
    return view(project)


# ---------------------------------------------------------------- step 6: build


class BuildBody(BaseModel):
    by: str = Field(min_length=1, max_length=80)
    writer: str = "template"
    consent: bool = False
    confirmed: bool = False  # an admin build with a paid model needs the estimate confirmed


def reviewed_writers(project: P.Project) -> set[tuple[str, str]]:
    """The writers (provider, model) whose questions already have a Gate 3 decision. A build with
    one of them again reuses its descriptions, so it gives the same questions, which cannot be
    reviewed twice."""
    run = project.run
    decided = {r.item_set for r in run.reviews.values() if r.status == "decided" and run.item_sets.get(r.item_set) == r.item_set_digest}
    if not decided:
        return set()
    return {(d.options.provider, d.options.model) for sid, d in project.pipeline.descriptions(run.id).items() if ItemOptions().set_id(sid) in decided}


REVIEWED = "Its questions were already reviewed. It would build the same ones again."


def writer_problem(project: P.Project, writer: str, model: str, me: Who, reviewed: set[tuple[str, str]] | None = None) -> str | None:
    """Why this model cannot write the descriptions, checked before anything is sent or counted."""
    if (writer, model) in (reviewed_writers(project) if reviewed is None else reviewed):
        return REVIEWED
    cap = me.run_cap if writer == "openai" else None
    if cap is not None:
        for d in project.pipeline.descriptions(project.run.id).values():
            if d.options.provider == writer and d.options.model == model and (d.usd or 0) >= cap:
                return f"This model has already used its ${cap:.0f} limit on this dataset."
    return measure(project, model).problem(cap, admin=me.admin)


@app.get("/api/projects/{project_id}/writers")
def writers(project: P.Project = Depends(project_of), me: Who = Depends(who)):
    """For each live model: what a build would cost, or why it cannot be used here."""
    reviewed = reviewed_writers(project)
    out: dict[str, Any] = {"template": {"problem": REVIEWED if ("template", "template") in reviewed else None, "usd": None, "cap": None}}
    for name, spec in config.PROVIDERS.items():
        if config.available(name):
            problem = writer_problem(project, name, spec["model"], me, reviewed)
            out[name] = {"problem": problem, "usd": None if problem else measure(project, spec["model"]).usd,
                         "cap": me.run_cap if name == "openai" else None}
    return out


@app.post("/api/projects/{project_id}/build")
def build(body: BuildBody, project: P.Project = Depends(project_of), me: Who = Depends(who)):
    idle(project)
    rid, live = project.run.id, body.writer != "template"
    spec = provider_of(body.writer) if live else None
    if live:
        if body.writer != "local" and not body.consent:
            raise ConsentRequired("Agree to what will be sent before a model writes descriptions.")
        problem = writer_problem(project, body.writer, spec["model"], me)
        if problem:
            raise UserFacing(f"{problem} Use TraceForge's own wording for this dataset.")
        if me.admin and body.writer == "openai" and not body.confirmed:
            raise UserFacing("Confirm the estimated cost before this build starts.")
        budget.begin(body.writer, me.visitor, me.address, project.id, me.run_cap if body.writer == "openai" else 0.0, admin=me.admin)
        options = DescribeOptions(provider=body.writer, model=spec["model"], effort=spec["effort"], thinking=spec["thinking"], timeout_s=240,
                                  base_url=config.LOCAL_URL if body.writer == "local" else None,
                                  cost_cap_usd=me.run_cap if body.writer == "openai" else None)
    else:
        if ("template", "template") in reviewed_writers(project):
            raise UserFacing(f"TraceForge's own wording: {REVIEWED} Choose another writer.")
        options = DescribeOptions(provider="template", model="template")
    project.update(pending="build")

    def work(job: Job) -> None:
        try:
            pipe = project.pipeline
            if pipe.store.load(rid).state.value == "families_approved":
                job.emit("phase", name="freeze")
                pipe.freeze(rid, body.by)
            job.check()
            plan, _ = pipe.frozen(rid)
            job.emit("phase", name="describe", total=len(plan.episodes))
            client = None
            if live:
                client = Watched(make_client(options), job, lambda r: budget.spend(body.writer, spec["model"], project.id, r))
            set_id = None
            for sid, d in pipe.descriptions(rid).items():
                if d.options.provider == options.provider and d.options.model == options.model and len(d.episodes) == len(plan.episodes):
                    set_id = sid
            if set_id is None:
                run, done = pipe.describe(rid, options, body.by, consent_by=body.by if live else None, client=client)
                set_id = next(s for s, d in pipe.descriptions(rid).items() if d.options == done.options)
            job.check()
            job.emit("phase", name="language")
            pipe.language(rid, body.by)
            job.check()
            job.emit("phase", name="items")
            pipe.items(rid, set_id=set_id, actor=body.by)
            project.update(pending=None)
        finally:
            budget.end(project.id)

    try:
        jobs.start(project.id, "build", work)
    except BaseException:
        budget.end(project.id)
        raise
    return view(project)


@app.get("/api/projects/{project_id}/items")
def items(project: P.Project = Depends(project_of)):
    run = project.run
    iid = next(reversed(run.item_sets))
    its = project.pipeline.item_set(run.id, iid)
    seal = sealview.view(project, iid, its)  # an example per type with its sealed answer, and a public and a sealed fact
    plan, _ = project.pipeline.frozen(run.id)
    d = project.pipeline.descriptions(run.id).get(its.description_set or "")
    sentences = []
    if d:
        ep = next((e for e in d.episodes.values() if e.output), None)
        if ep:
            sentences = [ep.output.summary.text, *[u.text for u in ep.output.units[:3]]]
    return {"id": iid, "total": len(its.items), "counts": its.counts(), "examples": seal["examples"], "facts": seal["facts"],
            "cut_episodes": seal["cut_episodes"], "reruns": seal["reruns"], "seal": plan.seal[:16],
            "private_facts": sum(e.private_facts for e in plan.episodes), "public_facts": sum(e.public_facts for e in plan.episodes),
            "episodes": len(plan.episodes), "writer": d.options.label() if d else None, "sentences": sentences,
            "accepted": sum(e.status == "accepted" for e in d.episodes.values()) if d else 0,
            "skips": [{"family": s.family.value, "reason": s.reason[:300]} for s in {(s.family, s.reason): s for s in its.skipped}.values()][:8]}


# ---------------------------------------------------------------- step 7: Gate 3


class ReviewBody(BaseModel):
    by: str = Field(min_length=1, max_length=80)
    route: Literal["self", "designated"] = "self"
    reviewer: str | None = Field(None, max_length=200)
    per_family: int = Field(2, ge=1, le=10)
    send_email: bool = False
    host_code: str = Field("", max_length=100)


@app.post("/api/projects/{project_id}/review")
def request_review(body: ReviewBody, request: Request, project: P.Project = Depends(project_of), me: Who = Depends(who)):
    idle(project)
    run = project.run
    route = Route.DESIGNATED if body.route == "designated" else Route.SELF_ATTESTED
    if body.send_email:
        if not config.email_ready():
            raise UserFacing("Email is not set up on this server. Create the link and send it yourself.")
        if not me.admin and not admin.password_ok(me.address, body.host_code):  # an admin visitor is not asked again
            raise UserFacing("That admin password is not right. Create the link without email instead.")
        budget.throttle("email", "all", 40, 86400)
    _, review, packet, token = project.pipeline.request_review(
        run.id, next(reversed(run.item_sets)), route, body.by, reviewer=body.reviewer if route is Route.DESIGNATED else None,
        options=ReviewOptions(per_family=body.per_family), expires_days=config.REVIEW_DAYS,
    )
    out: dict[str, Any] = {"review_id": review.review_id, "link": None, "emailed": False}
    if token:
        P.link_review(review.review_id, project)
        base = config.PUBLIC_URL or str(request.base_url).rstrip("/")
        # the token sits in the fragment, which browsers never send to a server or a log
        out["link"] = f"{base}/review/{review.review_id}#{token}"
        out["expires"] = review.expires_at.isoformat()
        if body.send_email:
            try:
                mail.send_review(body.reviewer.strip(), out["link"], len(packet.items), f"{review.expires_at:%d %B %Y}")
                out["emailed"] = True
            except Exception as exc:  # noqa: BLE001 - the link still works
                print("email failed:", type(exc).__name__, flush=True)
                out["email_problem"] = "The email could not be sent. Copy the link and send it yourself."
    return {**view(project), "review_made": out}


def packet_view(packet, review_id: str, digest: str, route: str) -> dict[str, Any]:
    names = _Names(packet)  # the core's own naming, so the card and the full packet agree
    out = []
    for p in packet.items:
        it, pub, prv = p.item, p.item.public, p.item.private
        out.append({
            "episode": names.episode(it.episode_id),
            "records": [{"name": names.episode(c.episode_id), "anchor": f"report-{c.episode_id}"} for c in p.context],
            "id": it.item_id, "position": p.position, "family": it.family.value, "question": pub.question[:6000],
            "spec": {"type": pub.answer_spec.answer_type, "unit": pub.answer_spec.unit, "rule": pub.answer_spec.rule[:600], "options": pub.answer_spec.options},
            "supplied": [{"condition": s.condition, "entity": s.entity, "quantity": s.quantity, "time": s.time, "value": s.value, "unit": s.unit} for s in pub.supplied[:14]],
            "answer": prv.answer_text[:3000], "claims": [c.text[:500] for c in prv.claims[:12]],
            "withheld": {"selector": prv.withheld.selector, "question": prv.withheld.reference_question} if prv.withheld else None,
            "completions": [{"value": c.value, "answer": c.answer_text[:300]} for c in prv.completions[:6]],
            "quality": {"status": it.quality.family_status.value, "evidence": it.quality.answer_evidence, "notes": [n[:300] for n in (*it.quality.caveats, *it.quality.notes)]},
            "facts": [{"name": f.name or f.ref, "roles": f.roles, "visibility": f.visibility,
                       "evidence": [{"at": e.pointer, "text": e.text[:500], "derived": e.derived} for e in f.evidence[:2]]} for f in p.facts[:10]],
            "more_facts": max(0, len(p.facts) - 10),
        })
    return {"review_id": review_id, "digest": digest, "route": route, "items": out, "instructions": INSTRUCTIONS, "categories": CATEGORIES,
            "family_notes": {k.value: v for k, v in FAMILY_NOTES.items()}, "attestation": ATTESTATION}


def open_review_id(project: P.Project) -> str:
    rid = next((k for k, r in project.run.reviews.items() if r.status == "open"), None)
    if rid is None:
        raise UserFacing("There is no open review.")
    return rid


def owner_packet(project: P.Project):
    """The owner of a self-attested review may judge it here. A designated packet is for its reviewer."""
    rid = open_review_id(project)
    review, packet = project.pipeline.review(project.run.id, rid)
    if review.route is Route.DESIGNATED:
        raise UserFacing("This packet is for the reviewer you named. Use the link you sent them.")
    return review, packet


@app.get("/api/projects/{project_id}/review")
def get_review(project: P.Project = Depends(project_of)):
    review, packet = owner_packet(project)
    return packet_view(packet, review.review_id, review.packet_digest, "self")


def html_page(packet) -> HTMLResponse:
    return HTMLResponse(packet_page(packet), headers={
        "Content-Security-Policy": "sandbox; default-src 'none'; style-src 'unsafe-inline'; font-src data:; img-src data:; frame-ancestors 'self'"})


@app.get("/api/projects/{project_id}/review/packet.html")
def review_html(project: P.Project = Depends(project_of)):
    return html_page(owner_packet(project)[1])


class Decision(BaseModel):
    by: str = Field(min_length=1, max_length=80)
    note: str | None = Field(None, max_length=2000)
    digest: str
    judgments: list[Judgment] = Field(max_length=120)
    attest: bool = False


@app.post("/api/projects/{project_id}/gate3")
def gate3(body: Decision, project: P.Project = Depends(project_of)):
    idle(project)
    rid = open_review_id(project)
    _, decision = project.pipeline.gate3(project.run.id, Gate3Request(decided_by=body.by, note=body.note, review_id=rid, packet_digest=body.digest,
                                                                     judgments=body.judgments, attestation=body.attest))
    return {**view(project), "decision": decision_view(decision)}


class Withdraw(BaseModel):
    by: str = Field(min_length=1, max_length=80)
    note: str = Field(min_length=1, max_length=500)


@app.post("/api/projects/{project_id}/review/withdraw")
def withdraw(body: Withdraw, project: P.Project = Depends(project_of)):
    idle(project)
    project.pipeline.withdraw_review(project.run.id, open_review_id(project), body.by, body.note)
    return view(project)


@app.post("/api/projects/{project_id}/reopen")
def reopen(body: Named, project: P.Project = Depends(project_of)):
    """After a reviewer found the data was read wrongly: back to Gate 1 on the same data."""
    idle(project)
    project.pipeline.reopen(project.run.id, body.by, "reopened after the review")
    return view(project)


def decision_view(d) -> dict[str, Any]:
    return {"outcome": d.outcome, "route": d.route.value, "by": d.decided_by, "at": d.decided_at.isoformat(), "note": d.note,
            "families": [{"family": f.family.value, "sampled": f.sampled, "errors": f.material_errors, "outcome": f.outcome, "reason": f.reason} for f in d.families]}


@app.get("/api/projects/{project_id}/decision")
def decision(project: P.Project = Depends(project_of)):
    run = project.run
    rid = next((k for k in reversed(run.reviews) if run.reviews[k].status == "decided" and is_current(run, run.reviews[k].item_set, run.reviews[k].item_set_digest)), None)
    return decision_view(project.pipeline.gate3_decision(run.id, rid)) if rid else None


# the reviewer's own page: no session, only the token


def reviewer_packet(review_id: str, token: str, request: Request):
    budget.throttle("review", address_of(request), 120, 600)
    project = P.find_review(review_id)
    return project, project.pipeline.open_review(project.run.id, review_id, token)


@app.get("/api/reviews/{review_id}")
def review_open(review_id: str, request: Request, x_review_token: str = Header("", max_length=100)):
    _, packet = reviewer_packet(review_id, x_review_token, request)
    return packet_view(packet, review_id, packet.digest(), "designated")


@app.get("/api/reviews/{review_id}/packet.html")
def review_open_html(review_id: str, request: Request, x_review_token: str = Header("", max_length=100)):
    return html_page(reviewer_packet(review_id, x_review_token, request)[1])


@app.post("/api/reviews/{review_id}/decide")
def review_decide(review_id: str, body: Decision, request: Request, x_review_token: str = Header("", max_length=100)):
    project, _ = reviewer_packet(review_id, x_review_token, request)
    idle(project)
    _, d = project.pipeline.gate3(project.run.id, Gate3Request(decided_by=body.by, note=body.note, review_id=review_id, packet_digest=body.digest,
                                                              judgments=body.judgments, token=x_review_token))
    (config.DATA / "reviews" / f"{review_id}.json").unlink(missing_ok=True)
    return decision_view(d)


# ---------------------------------------------------------------- step 8: the package


class PackageBody(BaseModel):
    by: str = Field(min_length=1, max_length=80)
    draft: bool = False


@app.post("/api/projects/{project_id}/package")
def package(body: PackageBody, project: P.Project = Depends(project_of)):
    run = idle(project).run

    def work(job: Job) -> None:
        job.emit("phase", name="package")
        project.pipeline.package(run.id, next(reversed(run.item_sets)), draft=body.draft, actor=body.by)

    jobs.start(project.id, "package", work)
    return view(project)


def package_folder(project: P.Project) -> tuple[str, Path]:
    run = project.run
    # only a package of the newest questions: one made from an earlier set is not this set's package
    pid = next((k for k in reversed(run.packages) if is_current(run, run.packages[k].item_set, run.packages[k].item_set_digest)), None) if run else None
    if pid is None:
        raise UserFacing("There is no package of these questions yet.")
    return pid, project.folder / "runs" / run.id / "packages" / pid


@app.get("/api/projects/{project_id}/package")
def package_info(project: P.Project = Depends(project_of)):
    pid, folder = package_folder(project)
    rec = project.run.packages[pid]
    halves = {}
    for half in ("public", "private"):
        halves[half] = [{"path": p.relative_to(folder / half).as_posix(), "size": p.stat().st_size} for p in sorted((folder / half).rglob("*")) if p.is_file()]
    return {"id": pid, "status": rec.status, "items": rec.items, "public_manifest": rec.public_manifest, "private_manifest": rec.private_manifest,
            "stamp": STAMP, "halves": halves, "datasheet": (folder / "public" / "datasheet.md").read_text(encoding="utf-8")[:20000]}


@app.get("/api/projects/{project_id}/package/{half}.zip")
def package_zip(half: Literal["public", "private"], project: P.Project = Depends(project_of)):
    pid, folder = package_folder(project)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted((folder / half).rglob("*")):
            if p.is_file():
                zf.write(p, f"{pid}-{half}/{p.relative_to(folder / half).as_posix()}")
    return Response(buf.getvalue(), media_type="application/zip", headers={"Content-Disposition": f'attachment; filename="{pid}-{half}.zip"'})


# ---------------------------------------------------------------- the page itself


@app.get("/api/{rest:path}")
def no_api(rest: str):
    return problems(404, "Not found.")


@app.get("/{path:path}")
def page(path: str):
    if not config.DIST.exists():
        return HTMLResponse("<p>The page is not built yet. Run <code>npm run build</code> in webapp/frontend.</p>")
    target = (config.DIST / path).resolve()
    if path and target.is_relative_to(config.DIST.resolve()) and target.is_file():
        cache = "public, max-age=31536000, immutable" if path.startswith("assets/") else "no-cache"
        return FileResponse(target, headers={"Cache-Control": cache})
    return FileResponse(config.DIST / "index.html", headers={"Cache-Control": "no-cache"})


__all__ = ["app", "InvalidTransition"]
