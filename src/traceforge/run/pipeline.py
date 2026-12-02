"""The run service: legal transitions between stages, wired to the gate rules and the store."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import shutil
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, ValidationError

from traceforge.capability.contracts import Family
from traceforge.capability.report import CapabilityReport, build_report
from traceforge import code_stamp
from traceforge.describe.cost import CappedClient, CostCapReached, check_cap
from traceforge.describe import DescribeOptions, DescriptionSet, LLMClient, LLMError, build_projection, describe_episode, make_client
from traceforge.describe.prompt import PROMPT_VERSION, schema_sha256
from traceforge.freeze import FreezeOptions, FreezePlan, PrivateSeal, PublicView, SealBroken, freeze, public_views, verify_seal
from traceforge.ingest import EditError, IngestError, IngestResult, MappingEdits, PlanNotExecutable, ReadingPlan, ingest, read_manifest
from traceforge.ingest.plan import edited_elements
from traceforge.items import ITEMS_VERSION, ItemOptions, ItemSet, ItemsMismatch, build_items, verify_items
from traceforge.language import LANGUAGE_VERSION, ComposedEpisode, LanguageLayer, build_layer, compose, verify_layer
from traceforge.link import PROMPT_VERSION as LINK_PROMPT_VERSION
from traceforge.link import WORD_MATCH, LinkOptions, LinkSet, apply_links, link_episode
from traceforge.link import schema_sha256 as link_schema_sha256
from traceforge.package import Package, PackageInputs, PackageRecord, ReviewHistory, build_package, write_package
from traceforge.review import (
    RUBRIC_VERSION,
    ExampleOptions,
    FamilySample,
    ReviewOptions,
    ReviewPacket,
    ReviewRequest,
    Route,
    WorkedExample,
    WorkedExampleRecord,
    build_packet,
    choose_item,
    draw_sample,
    run_example,
    to_view,
)
from traceforge.review.example import schema_sha256 as example_schema_sha256
from traceforge.run.gates import GateError, decide_gate1, decide_gate2, decide_gate3, report_digest, token_digest
from traceforge.run.models import (
    Action,
    Gate1Decision,
    Gate1Request,
    Gate2Decision,
    Gate2Request,
    Gate3Decision,
    Gate3Request,
    IngestSummary,
    MappingEditRequest,
    PlanEditRequest,
    ReviewRecord,
    Run,
    RunEvent,
    RunState,
    interpretation_digest,
)
from traceforge.run.store import RunStore
from traceforge.trace.model import Severity

S = RunState
# operation -> states it may start from
ALLOWED: dict[str, set[RunState]] = {
    "edit": {S.INGESTED},
    "gate1": {S.INGESTED},
    "link": {S.MAPPING_APPROVED, S.REPORTED},
    "report": {S.MAPPING_APPROVED},
    "gate2": {S.REPORTED},
    "freeze": {S.FAMILIES_APPROVED},
    "describe": {S.FROZEN, S.DESCRIBED},
    "language": {S.FROZEN, S.DESCRIBED},
    "items": {S.FROZEN, S.DESCRIBED},
    "worked-example": {S.FROZEN, S.DESCRIBED},
    "request-review": {S.FROZEN, S.DESCRIBED},
    "gate3": {S.AWAITING_REVIEW},
    "withdraw-review": {S.AWAITING_REVIEW},
    "package": {S.FROZEN, S.DESCRIBED, S.AWAITING_REVIEW},  # G4: a draft may be made while a review is out
    "resubmit": {S.NEEDS_REVISION},
    "reopen": {S.NEEDS_REVISION},
    "cancel": {
        S.INGESTED,
        S.MAPPING_APPROVED,
        S.REPORTED,
        S.NEEDS_REVISION,
        S.FAMILIES_APPROVED,
        S.FROZEN,
        S.DESCRIBED,
        S.AWAITING_REVIEW,
    },
}
# Reading a frozen run (its views, annotation, items) is also allowed while a review is out.
_READABLE = {S.FROZEN, S.DESCRIBED, S.AWAITING_REVIEW}
REVIEW_DAYS = 14  # how long a designated reviewer's token stays valid by default
_ADDRESS = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_AFTER_GATE = {
    "gate1": {Action.APPROVE: S.MAPPING_APPROVED, Action.REVISE: S.NEEDS_REVISION, Action.CANCEL: S.CANCELLED},
    "gate2": {Action.APPROVE: S.FAMILIES_APPROVED, Action.REVISE: S.NEEDS_REVISION, Action.CANCEL: S.CANCELLED},
}


class InvalidTransition(RuntimeError):
    pass


DESTINATIONS = {"claude": "the Anthropic API", "openai": "the OpenAI API", "ollama": "Ollama Cloud"}


class ConsentRequired(RuntimeError):
    """The chosen LLM would receive the data on another computer; someone must agree first."""


class DescribeInterrupted(RuntimeError):
    """The LLM could not be reached; progress so far is saved and the next call resumes."""


class LinkInterrupted(RuntimeError):
    """The LLM could not be reached while linking; progress so far is saved and the next call resumes."""


class ApprovalStale(RuntimeError):
    """The data no longer yields the capability report that Gate 2 approved."""


class DataChanged(RuntimeError):
    """The bundle on disk no longer matches the data on record; the run now needs revision."""


def next_operations(state: RunState) -> list[str]:
    return [op for op, states in ALLOWED.items() if state in states]


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Pipeline:
    def __init__(self, store: RunStore, clock: Callable[[], datetime] = _utcnow):
        self.store = store
        self.clock = clock

    # ------------------------------------------------------------------ stages

    def start(
        self,
        bundle: str | Path,
        actor: str | None = None,
        edits: MappingEdits | None = None,
        plan: ReadingPlan | None = None,
        proposal: BaseModel | None = None,
    ) -> Run:
        """Ingest a bundle and open a run waiting for Gate 1.

        ``edits`` are proposed mapping edits. ``plan`` is a reading plan (Stage 1), which wins
        over the manifest's adapter; ``proposal`` is the ingestion agent's receipted run that
        proposed it, stored once as ``reading-proposal``. A plan the manifest names inside the
        bundle becomes the run's plan too, so Gate 1 can edit it."""
        bundle = Path(bundle).resolve()
        result, summary = self._ingest(bundle, edits or MappingEdits(), strict=True, plan=plan)
        now = self.clock()
        run = Run(
            id=f"{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}",
            created_at=now,
            state=S.INGESTED,
            attempt=1,
            bundle_path=str(bundle),
            source_digest=summary.source_digest,
            mapping_edits=summary.mapping_edits,
            reading_plan=result.plan,
            history=[self._event(1, "ingested", actor, summary)],
        )
        artifacts: dict[str, BaseModel] = {"ingest": summary}
        if result.plan is not None:
            run.history[0].detail["plan"] = "proposed" if proposal is not None else ("given" if plan is not None else "bundled")
            artifacts["plan-1"] = result.plan
        if proposal is not None:
            if plan is None:
                raise GateError(["a reading proposal comes with the plan it proposed"])
            artifacts["reading-proposal"] = proposal
        return self.store.create(run, artifacts)

    def edit_mapping(self, run_id: str, request: MappingEditRequest) -> Run:
        """Replace the mapping edits of a run waiting for Gate 1 and re-read its data with them.

        Edits that refer to nothing in the data are refused. Edits that leave
        errors are kept, so the person can see the result and keep editing;
        Gate 1 still refuses to approve until no errors remain."""
        run = self._load_for("edit", run_id)
        if request.base_mapping_digest != run.mapping_digest:
            raise GateError(["the mapping was edited since you loaded it; reload and reapply your changes"])
        if request.edits.digest() == run.mapping_edits.digest():
            raise GateError(["these edits are already in effect"])
        summary = self._reread(run, request.edits)
        n = 1 + sum(e.kind == "gate1:edit" and e.attempt == run.attempt for e in run.history)
        run = self._move(
            run,
            S.INGESTED,
            "gate1:edit",
            request.decided_by,
            note=request.note,
            edit=n,
            changes=_edit_counts(summary.mapping_edits),
            findings=_finding_counts(summary),
        )
        run = run.model_copy(update={"mapping_edits": summary.mapping_edits})
        return self.store.commit(run, {"ingest": summary, f"edit-{n}": summary})

    def edit_plan(self, run_id: str, request: PlanEditRequest) -> Run:
        """Replace the reading plan of a run waiting for Gate 1 and re-read its data with it.

        Like a mapping edit: a plan that leaves errors is kept so the person can keep editing,
        and Gate 1 refuses to approve until none remain. A plan that cannot be executed at all
        is refused. Mapping edits that no longer fit the new reading are dropped with a warning.
        Each version is stored (``plan-N``), and the event counts the plan elements changed."""
        run = self._load_for("edit", run_id)
        if run.reading_plan is None:
            raise GateError(["this run's data is read by a registry adapter; it has no reading plan to edit"])
        if request.base_mapping_digest != run.mapping_digest:
            raise GateError(["the reading was edited since you loaded it; reload and reapply your changes"])
        if request.plan.digest() == run.plan_digest:
            raise GateError(["this reading plan is already in effect"])
        _, summary = self._reread_result(run, run.mapping_edits, strict=False, plan=request.plan)
        version = 2 + sum(e.kind == "gate1:plan-edit" and e.attempt == run.attempt for e in run.history)
        dropped = sum(_edit_counts(run.mapping_edits).values()) - sum(_edit_counts(summary.mapping_edits).values())
        run = self._move(
            run,
            S.INGESTED,
            "gate1:plan-edit",
            request.decided_by,
            note=request.note,
            version=version,
            elements_changed=edited_elements(run.reading_plan, request.plan),
            edits_dropped=dropped or None,
            findings=_finding_counts(summary),
        )
        run = run.model_copy(update={"reading_plan": request.plan, "mapping_edits": summary.mapping_edits})
        return self.store.commit(run, {"ingest": summary, f"plan-{version}": request.plan})

    def gate1(self, run_id: str, request: Gate1Request) -> Run:
        run = self._load_for("gate1", run_id)
        summary = self.store.read_artifact(run, "ingest", IngestSummary)
        decision = decide_gate1(summary, request, self.clock())
        run = self._move(run, _AFTER_GATE["gate1"][request.action], f"gate1:{request.action.value}", request.decided_by, note=request.note)
        return self.store.commit(run, {"gate1": decision})

    def link(
        self,
        run_id: str,
        options: LinkOptions,
        actor: str | None = None,
        consent_by: str | None = None,
        client: LLMClient | None = None,
    ) -> tuple[Run, LinkSet]:
        """Evidence linking (G2), between Gate 1 and the capability report: tie the facts of every
        episode that has text to the sentences that show them, as derived evidence.

        Each provider/model/settings combination fills its own link set, saved after each episode;
        calling again with the same settings continues it. A completed set becomes the run's link
        set: from the capability report on, the data is read with its links. Linking a run that
        already has its report sends it back to MAPPING_APPROVED, since the report must be rebuilt."""
        run = self._load_for("link", run_id)
        result, _ = self._reread_result(run, run.mapping_edits, linked=False)
        dataset = result.dataset
        if options.provider != WORD_MATCH:
            client = client or make_client(
                DescribeOptions(
                    provider=options.provider,
                    model=options.model,
                    base_url=options.base_url,
                    effort=options.effort,
                    refusal_fallbacks=options.refusal_fallbacks,
                    thinking=options.thinking,
                    timeout_s=options.timeout_s,
                )
            )
        else:
            client = None
        leaves = client is not None and client.leaves_machine
        destination = (DESTINATIONS.get(client.provider) or options.base_url or "a local server") if client else None
        if leaves and not (consent_by and consent_by.strip()):
            raise ConsentRequired(f"the episodes' texts would be sent to {destination}; name who agrees with consent_by")
        set_id = options.set_id(LINK_PROMPT_VERSION)
        if self.store.has_artifact(run, set_id):
            links = self.store.read_artifact(run, set_id, LinkSet)
            if (links.source_digest, links.mapping_digest) != (run.source_digest, run.mapping_digest):
                raise InvalidTransition(f"link set {set_id} was made for other data or another mapping")
            if len(links.episodes) == len(dataset.episodes) and run.link_set == set_id:
                raise InvalidTransition(f"already linked with these settings ({options.label()}, set {set_id})")
            if len(links.episodes) < len(dataset.episodes) and links.code != code_stamp():
                raise InvalidTransition(f"link set {set_id} was started by TraceForge {links.code or 'before 1.0.0'}, not {code_stamp()}; "
                                        "one set is made by one version")
        else:
            links = LinkSet(
                code=code_stamp(),
                prompt_version=LINK_PROMPT_VERSION,
                schema_sha256=link_schema_sha256(),
                options=options,
                source_digest=run.source_digest,
                mapping_digest=run.mapping_digest,
                started_at=self.clock(),
            )
        run = run.model_copy(update={"link_sets": {**run.link_sets, set_id: options.label()}})
        if leaves:
            links.consent.append(
                {"by": consent_by.strip(), "at": self.clock().isoformat(), "provider": client.provider, "model": client.model, "destination": destination}
            )
        todo = [e for e in dataset.episodes if e.id not in links.episodes]
        if options.limit:
            todo = todo[: options.limit]
        if client is not None:
            price = check_cap(client.provider, client.model, options.cost_cap_usd, options.prices)
            client = CappedClient(client, price, options.cost_cap_usd, spent=links.usd or 0.0)
        for ep in todo:
            try:
                links.episodes[ep.id] = link_episode(ep, dataset, client, options)
                if client is not None:
                    links.usd = round(client.spent, 6) if client.price is not None else None
            except (LLMError, CostCapReached) as exc:
                run = self.store.commit(
                    self._move(run, run.state, "link-interrupted", actor, set=set_id, reason=str(exc), done=len(links.episodes)),
                    {set_id: links},
                )
                raise LinkInterrupted(f"{exc} ({len(links.episodes)} episodes kept; link again to continue)") from exc
            run = self.store.commit(run, {set_id: links})
        complete = len(links.episodes) == len(dataset.episodes)
        counts = links.counts()
        if not complete:
            run = self._move(run, run.state, "link-progress", actor, set=set_id, done=len(links.episodes), total=len(dataset.episodes))
            return self.store.commit(run, {set_id: links}), links
        run = self._move(
            run,
            S.MAPPING_APPROVED,
            "linked",
            actor,
            set=set_id,
            provider=options.provider,
            model=options.model,
            report_discarded=True if run.state is S.REPORTED else None,
            **counts,
        )
        run = run.model_copy(update={"link_set": set_id, "link_digest": links.digest(), "report_digest": None})
        return self.store.commit(run, {set_id: links}), links

    def links(self, run_id: str) -> LinkSet | None:
        """The run's completed link set, checked against its recorded digest; None if it has none."""
        run = self.store.load(run_id)
        return self._link_set(run)

    def _link_set(self, run: Run) -> LinkSet | None:
        if run.link_set is None:
            return None
        links = self.store.read_artifact(run, run.link_set, LinkSet)
        if links.digest() != run.link_digest:
            raise InvalidTransition(f"the stored link set {run.link_set} does not match the digest on record")
        return links

    def build_report(self, run_id: str) -> tuple[Run, CapabilityReport, str]:
        """Re-read the approved data, check it is unchanged, and build the capability report."""
        run = self._load_for("report", run_id)
        result, _ = self._reread_result(run, run.mapping_edits)
        report = build_report(result.dataset)
        digest = report_digest(report)
        run = self._move(run, S.REPORTED, "report-built", None, report_digest=digest)
        run = run.model_copy(update={"report_digest": digest})
        return self.store.commit(run, {"report": report}), report, digest

    def report(self, run_id: str) -> tuple[CapabilityReport, str]:
        """The stored report of the current attempt, verified against its recorded digest."""
        run = self.store.load(run_id)
        if run.report_digest is None:
            raise InvalidTransition(f"run {run_id} has no capability report yet")
        report = self.store.read_artifact(run, "report", CapabilityReport)
        if report_digest(report) != run.report_digest:
            raise DataChanged("the stored capability report does not match its recorded digest")
        return report, run.report_digest

    def gate2(self, run_id: str, request: Gate2Request) -> Run:
        run = self._load_for("gate2", run_id)
        report, digest = self.report(run_id)
        decision = decide_gate2(report, digest, run.source_digest, run.mapping_digest, request, self.clock())
        run = self._move(
            run,
            _AFTER_GATE["gate2"][request.action],
            f"gate2:{request.action.value}",
            request.decided_by,
            note=request.note,
            approved=[a.family.value for a in decision.approved],
        )
        return self.store.commit(run, {"gate2": decision})

    def freeze(self, run_id: str, actor: str | None = None, options: FreezeOptions | None = None) -> Run:
        """Stage 3: fix splits and cutoffs for what Gate 2 approved, and seal the private truth."""
        run = self._load_for("freeze", run_id)
        result, _ = self._reread_result(run, run.mapping_edits)
        report, digest = self.report(run_id)
        if report_digest(build_report(result.dataset)) != digest:
            raise ApprovalStale(
                "this data no longer yields the capability report approved at Gate 2 "
                "(the evidence checker changed); cancel and start a new run"
            )
        decision = self.store.read_artifact(run, "gate2", Gate2Decision)
        gate2_digest = hashlib.sha256(decision.model_dump_json().encode()).hexdigest()
        plan, seal = freeze(result.dataset, decision, gate2_digest, options)
        run = self._move(
            run,
            S.FROZEN,
            "frozen",
            actor,
            seal=plan.seal,
            families={f.family.value: {"kept": len(f.episode_ids), "dropped": len(f.dropped)} for f in plan.families},
        )
        return self.store.commit(run, {"freeze": plan, "sealed": seal})

    def frozen(self, run_id: str) -> tuple[FreezePlan, dict[str, PublicView]]:
        """The freeze plan and the public views of a frozen run, after checking that the
        data, the public boundary and the sealed private truth are all unchanged."""
        _, plan, views = self._frozen(self.store.load(run_id))
        return plan, views

    def describe(
        self,
        run_id: str,
        options: DescribeOptions,
        actor: str | None = None,
        consent_by: str | None = None,
        client: LLMClient | None = None,
    ) -> tuple[Run, DescriptionSet]:
        """Stage 4: describe the public views with the chosen LLM, saving after each episode.

        Each provider/model/settings combination fills its own description set, so a
        run can be compared across models. Calling again with the same settings
        continues that set (after ``options.limit`` or an interruption). The run is
        DESCRIBED once any set covers every frozen episode."""
        run = self._load_for("describe", run_id)
        dataset, plan, views = self._frozen(run)
        client = client or make_client(options)
        destination = DESTINATIONS.get(client.provider) or options.base_url or "a local server"
        if client.leaves_machine and not (consent_by and consent_by.strip()):
            raise ConsentRequired(f"the public views would be sent to {destination}; name who agrees with consent_by")
        set_id = options.set_id(PROMPT_VERSION)
        if self.store.has_artifact(run, set_id):
            described = self.store.read_artifact(run, set_id, DescriptionSet)
            if described.freeze_seal != plan.seal:
                raise InvalidTransition(f"description set {set_id} was made for a different freeze")
            if len(described.episodes) == len(plan.episodes):
                raise InvalidTransition(f"already described with these settings ({options.label()}, set {set_id})")
            if described.code != code_stamp():
                raise InvalidTransition(f"description set {set_id} was started by TraceForge {described.code or 'before 1.0.0'}, not "
                                        f"{code_stamp()}; one set is made by one version: describe with other settings, or freeze a new run")
        else:
            described = DescriptionSet(
                code=code_stamp(),
                prompt_version=PROMPT_VERSION,
                schema_sha256=schema_sha256(),
                options=options,
                freeze_seal=plan.seal,
                started_at=self.clock(),
            )
        run = run.model_copy(update={"description_sets": {**run.description_sets, set_id: options.label()}})
        if client.leaves_machine:
            described.consent.append(
                {
                    "by": consent_by.strip(),
                    "at": self.clock().isoformat(),
                    "provider": client.provider,
                    "model": client.model,
                    "destination": destination,
                }
            )
        todo = [e.episode_id for e in plan.episodes if e.episode_id not in described.episodes]
        if options.limit:
            todo = todo[: options.limit]
        price = check_cap(client.provider, client.model, options.cost_cap_usd, options.prices)
        metered = CappedClient(client, price, options.cost_cap_usd, spent=described.usd or 0.0)
        for eid in todo:
            projection = build_projection(views[eid], dataset.vocabulary, options)
            try:
                described.episodes[eid] = describe_episode(projection, metered, options)
                described.usd = round(metered.spent, 6) if price is not None else None
            except (LLMError, CostCapReached) as exc:
                run = self.store.commit(
                    self._move(
                        run, run.state, "describe-interrupted", actor, set=set_id, reason=str(exc), done=len(described.episodes)
                    ),
                    {set_id: described},
                )
                raise DescribeInterrupted(f"{exc} ({len(described.episodes)} episodes kept; describe again to continue)") from exc
            run = self.store.commit(run, {set_id: described})
        complete = len(described.episodes) == len(plan.episodes)
        counts = {s: sum(d.status == s for d in described.episodes.values()) for s in ("accepted", "rejected", "skipped")}
        counts["repaired"] = sum(d.repaired and d.status == "accepted" for d in described.episodes.values())
        run = self._move(
            run,
            S.DESCRIBED if complete else run.state,
            "described" if complete else "describe-progress",
            actor,
            set=set_id,
            provider=client.provider,
            model=client.model,
            done=len(described.episodes),
            total=len(plan.episodes),
            **counts,
        )
        return self.store.commit(run, {set_id: described}), described

    def descriptions(self, run_id: str) -> dict[str, DescriptionSet]:
        """Every description set of the current attempt, by set id."""
        run = self.store.load(run_id)
        return {sid: self.store.read_artifact(run, sid, DescriptionSet) for sid in run.description_sets if self.store.has_artifact(run, sid)}

    def language(self, run_id: str, actor: str | None = None) -> tuple[Run, LanguageLayer]:
        """Stage 5: build the deterministic event and relation language from the public views.

        It needs no model and no description set, so it may run before, after or
        between describe calls. Calling it again re-verifies the stored layer
        against a fresh reconstruction and returns it unchanged; a layer made by
        an older version of the rules is rebuilt, and the rebuild is recorded. A
        layer that differs under the same version is refused."""
        run = self._load_for("language", run_id)
        dataset, plan, views = self._frozen(run)
        previous = None
        if self.store.has_artifact(run, "language"):
            try:
                stored = self.store.read_artifact(run, "language", LanguageLayer)
            except ValidationError:
                stored = None  # an older record shape
            if stored is not None and stored.version == LANGUAGE_VERSION:
                verify_layer(views, dataset.vocabulary, plan.seal, stored)
                return run, stored
            previous = stored.version if stored is not None else "an older format"
        layer = build_layer(views, dataset.vocabulary, plan.seal)
        digest = layer.digest()
        counts: dict[str, int] = {}
        for episode in layer.episodes.values():
            for claim in episode.claims():
                counts[claim.kind] = counts.get(claim.kind, 0) + 1
        kind, extra = ("language-rebuilt", {"previous_version": previous}) if previous else ("language-built", {})
        run = self._move(run, run.state, kind, actor, language_digest=digest, episodes=len(layer.episodes), **extra, **counts)
        run = run.model_copy(update={"language_digest": digest})
        return self.store.commit(run, {"language": layer}), layer

    def composed(self, run_id: str, set_id: str | None = None) -> dict[str, ComposedEpisode]:
        """Each episode's annotation: a description set's accepted sentences (if a set is
        named) joined with the verified event language."""
        run = self.store.load(run_id)
        return self._composed(run, *self._frozen(run), set_id)

    def _composed(self, run: Run, dataset, plan: FreezePlan, views: dict[str, PublicView], set_id: str | None) -> dict[str, ComposedEpisode]:
        layer = self._language(run, dataset, plan, views)
        described = self._description_set(run, plan, set_id) if set_id is not None else None
        return {
            eid: compose(language, described.episodes.get(eid) if described else None, set_id)
            for eid, language in layer.episodes.items()
        }

    def items(
        self, run_id: str, set_id: str | None = None, options: ItemOptions | None = None, actor: str | None = None
    ) -> tuple[Run, ItemSet]:
        """Stage 6: build the QA items of the families approved at Gate 2, each with a
        public and a private part, from the frozen run. Deterministic: no model is called.

        Items need the event language (their episodes' annotation) and, if ``set_id``
        names a description set, that set must cover every frozen episode; each
        annotation and choice of options is its own item set, so packages from
        different LLMs stay apart. Calling again re-verifies the stored set against a
        fresh reconstruction and returns it unchanged; a set made by an older version
        of the builders, or before the event language was rebuilt, is rebuilt and the
        rebuild recorded."""
        run = self._load_for("items", run_id)
        dataset, plan, views = self._frozen(run)
        self._language(run, dataset, plan, views)
        if set_id is not None:
            described = self._description_set(run, plan, set_id)
            if len(described.episodes) != len(plan.episodes):
                raise InvalidTransition(
                    f"description set {set_id} covers {len(described.episodes)} of {len(plan.episodes)} episodes; describe again to finish it"
                )
        options = options or ItemOptions()
        item_set_id = options.set_id(set_id)
        seal = self.store.read_artifact(run, "sealed", PrivateSeal)
        statuses = self._approved_statuses(run, plan)
        previous = None
        if self.store.has_artifact(run, item_set_id):
            try:
                stored = self.store.read_artifact(run, item_set_id, ItemSet)
            except ValidationError:
                stored = None  # an older record shape
            if stored is not None and stored.version == ITEMS_VERSION and stored.language_digest == run.language_digest:
                verify_items(stored, dataset, plan, seal, views, statuses, run.language_digest)
                return run, stored
            if stored is None:
                previous = "an older format"
            elif stored.version != ITEMS_VERSION:
                previous = stored.version
            else:
                previous = f"{stored.version} with an earlier event language"  # the language was rebuilt since
        built = build_items(dataset, plan, seal, views, statuses, run.language_digest, set_id, options)
        digest = built.digest()
        kind, extra = ("items-rebuilt", {"previous_version": previous}) if previous else ("items-built", {})
        counts = {family: row["items"] for family, row in built.counts().items()}
        run = self._move(
            run, run.state, kind, actor, set=item_set_id, description_set=set_id, items=len(built.items), skipped=len(built.skipped), **extra, **counts
        )
        run = run.model_copy(update={"item_sets": {**run.item_sets, item_set_id: digest}})
        return self.store.commit(run, {item_set_id: built}), built

    def item_set(self, run_id: str, item_set_id: str) -> ItemSet:
        """A stored item set of the current attempt, checked against its recorded digest and
        against a fresh reconstruction from the frozen run."""
        run = self.store.load(run_id)
        return self._item_set(run, *self._frozen(run), item_set_id)

    def _item_set(self, run: Run, dataset, plan: FreezePlan, views: dict[str, PublicView], item_set_id: str) -> ItemSet:
        if item_set_id not in run.item_sets or not self.store.has_artifact(run, item_set_id):
            raise InvalidTransition(f"run {run.id} has no item set {item_set_id}; it has {', '.join(run.item_sets) or 'none'}")
        self._language(run, dataset, plan, views)
        stored = self.store.read_artifact(run, item_set_id, ItemSet)
        if stored.digest() != run.item_sets[item_set_id]:
            raise InvalidTransition(f"the stored item set {item_set_id} does not match the digest on record")
        seal = self.store.read_artifact(run, "sealed", PrivateSeal)
        verify_items(stored, dataset, plan, seal, views, self._approved_statuses(run, plan), run.language_digest)
        return stored

    # ------------------------------------------------------------------ Gate 3

    def request_review(
        self,
        run_id: str,
        item_set_id: str,
        route: Route,
        requested_by: str,
        reviewer: str | None = None,
        options: ReviewOptions | None = None,
        expires_days: float = REVIEW_DAYS,
        example: str | None = None,
    ) -> tuple[Run, ReviewRequest, ReviewPacket, str | None]:
        """Gate 3, step 1: sample an item set and build the packet for review.

        Designated route: ``reviewer`` is the address the packet goes to; a token is
        returned once (only its digest is kept) and must come back with the judgments
        before it expires. Self-attested route: whoever decides must tick the
        attestation. The run waits in AWAITING_REVIEW. Items that already have a decision
        cannot be reviewed again, so a failed family is retried only through new items
        (another item set, or this one rebuilt after a repair or a language rebuild).
        ``example`` names a finished worked example of these items for the packet to show."""
        run = self._load_for("request-review", run_id)
        problems = []
        if not requested_by.strip():
            problems.append("must name who is requesting the review")
        if route is Route.DESIGNATED:
            if not reviewer or not _ADDRESS.match(reviewer.strip()):
                problems.append("a designated review needs the reviewer's email address")
            if not expires_days > 0:
                problems.append("the review link must expire after a positive number of days")
        elif reviewer:
            problems.append("a self-attested review has no designated reviewer")
        current = run.item_sets.get(item_set_id)
        decided = [rid for rid, r in run.reviews.items() if (r.item_set, r.item_set_digest, r.status) == (item_set_id, current, "decided")]
        if decided:
            problems.append(f"these items of {item_set_id} were already decided in {decided[0]}; build new items to review again")
        if problems:
            raise GateError(problems)
        dataset, plan, views = self._frozen(run)
        items = self._item_set(run, dataset, plan, views, item_set_id)
        options = options or ReviewOptions()
        samples = draw_sample(items, options, items.digest())
        if not samples:
            raise GateError([f"item set {item_set_id} has no items to review"])
        now = self.clock()
        reviewer = reviewer.strip() if route is Route.DESIGNATED else requested_by.strip()
        body = f"{item_set_id}\0{options.model_dump_json()}\0{route.value}\0{reviewer}\0{now.isoformat()}\0{len(run.history)}"
        review_id = "review-" + hashlib.sha256(body.encode()).hexdigest()[:12]
        shown = self._example_view(run, example, items.digest()) if example else None
        packet = build_packet(review_id, items, samples, dataset, plan, views, self._composed(run, dataset, plan, views, items.description_set), shown)
        token = secrets.token_urlsafe(32) if route is Route.DESIGNATED else None
        review = ReviewRequest(
            code=code_stamp(),
            review_id=review_id,
            item_set_id=item_set_id,
            item_set_digest=items.digest(),
            description_set=items.description_set,
            options=options,
            worked_example=example,
            samples=samples,
            route=route,
            reviewer=reviewer,
            requested_by=requested_by.strip(),
            requested_at=now,
            expires_at=now + timedelta(days=expires_days) if token else None,
            token_sha256=token_digest(token) if token else None,
            resume_state=run.state.value,
            rubric_version=RUBRIC_VERSION,
            packet_digest=packet.digest(),
        )
        run = self._move(
            run,
            S.AWAITING_REVIEW,
            "review-requested",
            requested_by.strip(),
            review=review_id,
            item_set=item_set_id,
            route=route.value,
            reviewer=reviewer,
            sampled={s.family.value: len(s.sampled) for s in samples},
            expires_at=review.expires_at.isoformat() if review.expires_at else None,
        )
        record = ReviewRecord(item_set=item_set_id, item_set_digest=review.item_set_digest, route=route, status="open")
        run = run.model_copy(update={"reviews": {**run.reviews, review_id: record}})
        return self.store.commit(run, {review_id: review}), review, packet, token

    def review(self, run_id: str, review_id: str) -> tuple[ReviewRequest, ReviewPacket]:
        """A review request and its packet, rebuilt from the frozen run and checked against
        the digest it was sent with. For the run's owner; a reviewer uses ``open_review``."""
        run = self.store.load(run_id)
        review = self._review_request(run, review_id)
        packet = self._rebuild_packet(run, review)
        if packet.digest() != review.packet_digest:
            raise InvalidTransition(f"the items of {review_id} changed since its packet was made; withdraw it and request a new review")
        return review, packet

    def open_review(self, run_id: str, review_id: str, token: str) -> ReviewPacket:
        """The packet as a designated reviewer sees it: only with the review's token, only while
        the review is open and the token has not expired. Viewing changes nothing."""
        run = self.store.load(run_id)
        review = self._review_request(run, review_id)
        record = run.reviews[review_id]
        if review.route is not Route.DESIGNATED or review.token_sha256 is None:
            raise GateError(["this review is self-attested; it has no reviewer link"])
        if not hmac.compare_digest(token_digest(token), review.token_sha256):
            raise GateError(["the review token is not valid for this review"])
        if record.status != "open" or run.state is not S.AWAITING_REVIEW:
            raise GateError([f"review {review_id} is {record.status}; there is nothing to review"])
        if review.expires_at is not None and self.clock() > review.expires_at:
            raise GateError([f"the review link expired at {review.expires_at:%Y-%m-%d %H:%M} UTC"])
        return self.review(run_id, review_id)[1]

    def gate3(self, run_id: str, request: Gate3Request) -> tuple[Run, Gate3Decision]:
        """Gate 3, step 2: record the judgments and apply G3's rules. Items judged material
        errors are dropped; a family with more than 20% of its sample in error is regenerated
        once, then demoted; a mapping error sends the run back to Gate 1."""
        run = self._load_for("gate3", run_id)
        record = run.reviews.get(request.review_id)
        if record is None or record.status != "open":
            status = record.status if record else "not on record"
            raise GateError([f"review {request.review_id} is {status}; only the open review can be decided"])
        review = self._review_request(run, request.review_id)
        packet = self._rebuild_packet(run, review)
        earlier = [r for r in run.reviews.values() if r.status == "decided"]
        regenerated = {Family(f) for r in earlier for f, o in r.families.items() if o == "regenerate"}
        demoted = {Family(f) for r in earlier for f, o in r.families.items() if o == "demoted"}
        decision = decide_gate3(review, packet.digest(), request, regenerated, demoted, self.clock())
        state = S.NEEDS_REVISION if decision.outcome == "back-to-gate1" else RunState(review.resume_state)
        families = {f.family.value: f.outcome for f in decision.families}
        run = self._move(
            run,
            state,
            f"gate3:{decision.outcome}",
            request.decided_by,
            note=request.note,
            review=review.review_id,
            route=review.route.value,
            families=families,
            dropped=sum(len(f.dropped) for f in decision.families),
            mapping_errors=decision.mapping_errors or None,
        )
        record = record.model_copy(update={"status": "decided", "outcome": decision.outcome, "families": families})
        run = run.model_copy(update={"reviews": {**run.reviews, review.review_id: record}})
        return self.store.commit(run, {_decision_name(review.review_id): decision}), decision

    def gate3_decision(self, run_id: str, review_id: str) -> Gate3Decision:
        run = self.store.load(run_id)
        record = run.reviews.get(review_id)
        if record is None or record.status != "decided":
            raise InvalidTransition(f"review {review_id} of run {run_id} has no decision")
        return self.store.read_artifact(run, _decision_name(review_id), Gate3Decision)

    def withdraw_review(self, run_id: str, review_id: str, actor: str, note: str | None) -> Run:
        """Close the open review without a decision (the reviewer is unavailable, the token
        leaked, the items must change). The run returns to where it was."""
        run = self._load_for("withdraw-review", run_id)
        record = run.reviews.get(review_id)
        if record is None or record.status != "open":
            status = record.status if record else "not on record"
            raise GateError([f"review {review_id} is {status}; only the open review can be withdrawn"])
        if not actor.strip() or not (note and note.strip()):
            raise GateError(["withdrawing a review needs who is withdrawing it and a note saying why"])
        review = self._review_request(run, review_id)
        run = self._move(run, RunState(review.resume_state), "review-withdrawn", actor.strip(), review=review_id, note=note.strip())
        run = run.model_copy(update={"reviews": {**run.reviews, review_id: record.model_copy(update={"status": "withdrawn"})}})
        return self.store.commit(run)

    def _review_request(self, run: Run, review_id: str) -> ReviewRequest:
        if review_id not in run.reviews or not self.store.has_artifact(run, review_id):
            raise InvalidTransition(f"run {run.id} has no review {review_id}; it has {', '.join(run.reviews) or 'none'}")
        return self.store.read_artifact(run, review_id, ReviewRequest)

    def _rebuild_packet(self, run: Run, review: ReviewRequest) -> ReviewPacket:
        dataset, plan, views = self._frozen(run)
        try:
            items = self._item_set(run, dataset, plan, views, review.item_set_id)
        except ItemsMismatch as exc:
            # e.g. TraceForge was upgraded while the review was out
            raise InvalidTransition(
                f"{exc}; the items of {review.review_id} can no longer be rebuilt as they were sent, so withdraw it and request a new review"
            ) from exc
        if items.digest() != review.item_set_digest:
            raise InvalidTransition(f"item set {review.item_set_id} changed since {review.review_id} was requested")
        composed = self._composed(run, dataset, plan, views, items.description_set)
        shown = self._example_view(run, review.worked_example, items.digest()) if review.worked_example else None
        return build_packet(review.review_id, items, review.samples, dataset, plan, views, composed, shown)

    def worked_example(
        self,
        run_id: str,
        item_set_id: str,
        options: ExampleOptions,
        actor: str | None = None,
        consent_by: str | None = None,
        rerun_reason: str | None = None,
        client: LLMClient | None = None,
        cost_cap_usd: float | None = None,
    ) -> tuple[Run, str, WorkedExample]:
        """An agent reviews one direct question by the rubric and records its steps, for the
        requester to read and, if it holds up, for the packet to show. It is guidance: nothing
        here can reach a judgment. The question is drawn by a seed from the items' digest. Running
        again needs a stated reason, and every run stays on record."""
        run = self._load_for("worked-example", run_id)
        dataset, plan, views = self._frozen(run)
        items = self._item_set(run, dataset, plan, views, item_set_id)
        digest = items.digest()
        item = choose_item(items, digest)
        if item is None:
            raise GateError([f"item set {item_set_id} has no direct question, so it can have no worked example"])
        earlier = [r for r in run.worked_examples.values() if r.item_set_digest == digest]
        reason = (rerun_reason or "").strip() or None
        if not reason and any(r.status == "finished" for r in earlier):  # a run that failed gave nobody anything to read
            raise GateError(["these items already have a worked example; run again only for a stated reason, such as a factual mistake in it"])
        if reason and not earlier:
            raise GateError(["these items have no worked example yet, so there is nothing to rerun"])
        client = client or make_client(options.client_options())
        destination = DESTINATIONS.get(client.provider) or options.base_url or "a local server"
        if client.leaves_machine and not (consent_by and consent_by.strip()):
            raise ConsentRequired(f"the question, its private answer and its source text would be sent to {destination}; name who agrees with consent_by")
        consent = (
            [{"by": consent_by.strip(), "at": self.clock().isoformat(), "provider": client.provider, "model": client.model, "destination": destination}]
            if client.leaves_machine
            else []
        )
        one = [FamilySample(family=item.family, population=1, episodes=1, sampled=[item.item_id])]
        composed = self._composed(run, dataset, plan, views, items.description_set)
        packet = build_packet("worked-example", items, one, dataset, plan, views, composed)
        started = self.clock()
        price = check_cap(client.provider, client.model, cost_cap_usd)
        metered = CappedClient(client, price, cost_cap_usd)
        try:
            result = run_example(packet.items[0], metered, options)
        except CostCapReached as exc:
            raise GateError([f"the worked example stopped: {exc}; nothing was kept"]) from exc
        number = len(earlier) + 1
        body = f"{digest}\0{number}\0{options.label()}"
        example_id = "example-" + hashlib.sha256(body.encode()).hexdigest()[:12]
        example = WorkedExample(
            code=code_stamp(),
            schema_sha256=example_schema_sha256(),
            options=options,
            item_set=item_set_id,
            item_set_digest=digest,
            item_id=item.item_id,
            number=number,
            rerun_reason=reason,
            consent=consent,
            started_at=started,
            status=result.status,
            finding=result.finding,
            repaired=result.repaired,
            steps=result.steps,
            final=result.final,
            attempts=result.attempts,
        )
        record = WorkedExampleRecord(
            item_set=item_set_id,
            item_set_digest=digest,
            item_id=item.item_id,
            number=number,
            label=options.label(),
            status=example.status,
            judgment=(example.final or {}).get("judgment"),
            rerun_reason=reason,
            digest=example.digest(),
        )
        run = self._move(run, run.state, "worked-example", actor, example=example_id, item=item.item_id, status=example.status, rerun=reason)
        run = run.model_copy(update={"worked_examples": {**run.worked_examples, example_id: record}})
        return self.store.commit(run, {example_id: example}), example_id, example

    def worked_examples(self, run_id: str) -> dict[str, WorkedExample]:
        """Every worked example of the current attempt, each checked against the digest on record."""
        run = self.store.load(run_id)
        return {eid: self._stored_example(run, eid) for eid in run.worked_examples}

    def _stored_example(self, run: Run, example_id: str) -> WorkedExample:
        record = run.worked_examples.get(example_id)
        if record is None or not self.store.has_artifact(run, example_id):
            raise InvalidTransition(f"run {run.id} has no worked example {example_id}; it has {', '.join(run.worked_examples) or 'none'}")
        example = self.store.read_artifact(run, example_id, WorkedExample)
        if example.digest() != record.digest:
            raise InvalidTransition(f"the stored worked example {example_id} does not match the digest on record")
        return example

    def _example_view(self, run: Run, example_id: str, items_digest: str):
        example = self._stored_example(run, example_id)
        if example.item_set_digest != items_digest:
            raise GateError([f"worked example {example_id} was made for other items; make a new one for these"])
        if example.status != "finished":
            raise GateError([f"worked example {example_id} failed ({example.finding}), so it cannot go in a packet"])
        return to_view(example)

    # ------------------------------------------------------------------ Stage 7

    def package(
        self, run_id: str, item_set_id: str, parent: str | Path | None = None, draft: bool = False, actor: str | None = None
    ) -> tuple[Run, Package, Path]:
        """Stage 7: write an item set as a package in ``parent`` (default <runs>/<run>/packages).

        A final package holds the families Gate 3 passed on these very items (the item set's
        current digest), minus the items judged material errors. A draft (G4) holds every family
        of items that have no decision yet, and every record says it is a draft. The run's state
        does not change; the package is recorded with the digests of its two manifests."""
        run = self._load_for("package", run_id)
        dataset, plan, views = self._frozen(run)
        items = self._item_set(run, dataset, plan, views, item_set_id)
        digest = items.digest()
        reviews = [self._review_history(run, rid) for rid, r in run.reviews.items() if r.item_set == item_set_id]
        decided = [h for h in reviews if h.record.status == "decided" and h.review.item_set_digest == digest]
        open_ = [h.review.review_id for h in reviews if h.record.status == "open" and h.review.item_set_digest == digest]
        if len(decided) > 1:
            raise InvalidTransition(f"these items have {len(decided)} Gate 3 decisions on record; expected one")
        if draft and decided:
            raise GateError([f"these items were decided in {decided[0].review.review_id}; make the final package instead of a draft"])
        if not draft:
            if open_:
                raise GateError([f"these items are under review ({open_[0]}); wait for the Gate 3 decision, or make a draft"])
            if not decided:
                raise GateError([f"these items of {item_set_id} have no Gate 3 decision; request a review, or make a draft"])
            if decided[0].decision.outcome != "packageable":
                raise GateError(
                    [
                        f"no family passed Gate 3 in {decided[0].review.review_id} ({decided[0].decision.outcome}); "
                        "build new items (another description set, or other item options) and review them"
                    ]
                )
        gate1 = self.store.read_artifact(run, "gate1", Gate1Decision)
        if gate1.action is not Action.APPROVE or gate1.review_digest != run.review_digest:
            raise InvalidTransition("the stored Gate 1 decision is not the approval of this data and mapping")
        summary = self.store.read_artifact(run, "ingest", IngestSummary)
        report, digest_of_report = self.report(run_id)
        if summary.source_digest != run.source_digest or digest_of_report != plan.report_digest:
            raise InvalidTransition("the stored ingest summary or capability report is not the one this run was frozen from")
        self._approved_statuses(run, plan)  # checks the Gate 2 decision is the one the freeze was made for
        inputs = PackageInputs(
            run_id=run.id,
            attempt=run.attempt,
            draft=draft,
            manifest=read_manifest(run.bundle_path),  # the bundle was just found unchanged, manifest included
            dataset=dataset,
            plan=plan,
            seal=self.store.read_artifact(run, "sealed", PrivateSeal),
            views=views,
            composed=self._composed(run, dataset, plan, views, items.description_set),
            item_set_id=item_set_id,
            items=items,
            ingest=summary,
            gate1=gate1,
            report=report,
            report_digest=digest_of_report,
            gate2=self.store.read_artifact(run, "gate2", Gate2Decision),
            language_version=LANGUAGE_VERSION,
            language_digest=run.language_digest,
            links=self._link_set(run),
            link_set_id=run.link_set,
            described=self._description_set(run, plan, items.description_set) if items.description_set else None,
            reviews=reviews,
            decided=decided[0] if decided else None,
            worked_examples={k: v.model_dump(mode="json") for k, v in run.worked_examples.items()},
        )
        package = build_package(inputs)
        folder = write_package(package, Path(parent) if parent is not None else self.store.root / run.id / "packages")
        review_id = decided[0].review.review_id if decided else None
        record = PackageRecord(
            item_set=item_set_id,
            item_set_digest=digest,
            status=package.status,
            review_id=review_id,
            public_manifest=hashlib.sha256(package.files["public/manifest.json"]).hexdigest(),
            private_manifest=hashlib.sha256(package.files["private/manifest.json"]).hexdigest(),
            items=package.items,
        )
        run = self._move(
            run,
            run.state,
            "packaged",
            actor,
            package=package.package_id,
            item_set=item_set_id,
            status=package.status,
            review=review_id,
            items=package.items,
            families=package.families,
            left_out=sorted(package.left_out) or None,
            folder=str(folder),
        )
        run = run.model_copy(update={"packages": {**run.packages, package.package_id: record}})
        try:
            return self.store.commit(run), package, folder
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)  # not on record, so not left behind
            raise

    def _review_history(self, run: Run, review_id: str) -> ReviewHistory:
        record = run.reviews[review_id]
        decision = self.store.read_artifact(run, _decision_name(review_id), Gate3Decision) if record.status == "decided" else None
        withdrawn = next(
            (
                e
                for e in reversed(run.history)
                if e.kind == "review-withdrawn" and e.attempt == run.attempt and e.detail.get("review") == review_id
            ),
            None,
        )
        review = self._review_request(run, review_id)
        example = self._stored_example(run, review.worked_example) if review.worked_example else None
        return ReviewHistory(review=review, record=record, decision=decision, withdrawn=withdrawn, example=example)

    def _language(self, run: Run, dataset, plan: FreezePlan, views: dict[str, PublicView]) -> LanguageLayer:
        """The stored event language, verified against its digest and a fresh reconstruction."""
        if run.language_digest is None or not self.store.has_artifact(run, "language"):
            raise InvalidTransition(f"run {run.id} has no event language yet; run language first")
        layer = self.store.read_artifact(run, "language", LanguageLayer)
        if layer.version != LANGUAGE_VERSION:
            raise InvalidTransition(f"the event language was made by {layer.version}; run language again to rebuild it")
        if layer.digest() != run.language_digest:
            raise InvalidTransition("the stored event language does not match the digest on record")
        verify_layer(views, dataset.vocabulary, plan.seal, layer)
        return layer

    def _description_set(self, run: Run, plan: FreezePlan, set_id: str) -> DescriptionSet:
        sets = self.descriptions(run.id)
        if set_id not in sets:
            raise InvalidTransition(f"run {run.id} has no description set {set_id}; it has {', '.join(sets) or 'none'}")
        if sets[set_id].freeze_seal != plan.seal:
            raise InvalidTransition(f"description set {set_id} was made for a different freeze")
        return sets[set_id]

    def _approved_statuses(self, run: Run, plan: FreezePlan) -> dict:
        """Each approved family's Gate 2 status, from the decision the freeze was made for."""
        decision = self.store.read_artifact(run, "gate2", Gate2Decision)
        if hashlib.sha256(decision.model_dump_json().encode()).hexdigest() != plan.gate2_digest:
            raise InvalidTransition("the stored Gate 2 decision is not the one this run was frozen for")
        return {a.family: a.status for a in decision.approved}

    def _frozen(self, run: Run):
        if run.state not in _READABLE:
            raise InvalidTransition(f"run {run.id} is {run.state.value}, not frozen")
        result, _ = self._reread_result(run, run.mapping_edits)
        plan = self.store.read_artifact(run, "freeze", FreezePlan)
        try:
            verify_seal(result.dataset, plan, self.store.read_artifact(run, "sealed", PrivateSeal))
            return result.dataset, plan, public_views(result.dataset, plan)
        except SealBroken as exc:
            # The bundle was just confirmed unchanged, so the mapping of it is what differs.
            raise SealBroken(
                f"{exc}. The bundle is unchanged, so TraceForge or its adapter now maps it differently "
                "than when this run was frozen; start a new run from the bundle"
            ) from exc

    def resubmit(self, run_id: str, bundle: str | Path, actor: str) -> Run:
        """Bring revised data into a run waiting for revision; it returns to Gate 1.

        Earlier mapping edits are carried over; any that no longer fit the new
        data are dropped and reported as warnings."""
        run = self._load_for("resubmit", run_id)
        bundle = Path(bundle).resolve()
        result, summary = self._ingest(bundle, run.mapping_edits, strict=False, plan=run.reading_plan)
        if summary.source_digest == run.source_digest:
            raise GateError(["the resubmitted data is identical to the data sent back for revision"])
        attempt = run.attempt + 1
        run = run.model_copy(
            update={
                "state": S.INGESTED,
                "attempt": attempt,
                "bundle_path": str(bundle),
                "source_digest": summary.source_digest,
                "mapping_edits": summary.mapping_edits,
                "reading_plan": result.plan,  # the run's plan, or one the revised bundle names
                "report_digest": None,
                "link_sets": {},
                "link_set": None,
                "link_digest": None,
                "worked_examples": {},
                "description_sets": {},
                "language_digest": None,
                "item_sets": {},
                "reviews": {},
                "packages": {},
                "history": [*run.history, self._event(attempt, "resubmitted", actor, summary)],
            }
        )
        return self.store.commit(run, self._attempt_artifacts(run, summary))

    def reopen(self, run_id: str, actor: str, note: str | None = None) -> Run:
        """Bring a run waiting for revision back to Gate 1 with the same data, so its mapping
        can be corrected (a Gate 3 mapping error, or a Gate 2 revision about how the data was
        read). Everything after Gate 1 is redone in the next attempt; earlier attempts stay
        on record. Changed data must be resubmitted instead."""
        run = self._load_for("reopen", run_id)
        if not actor.strip():
            raise GateError(["must name who is reopening the run"])
        try:
            result, summary = self._ingest(Path(run.bundle_path), run.mapping_edits, strict=False, plan=run.reading_plan)
        except IngestError as exc:
            raise GateError([f"the run's bundle can no longer be read ({exc}); resubmit a readable bundle"]) from exc
        if summary.source_digest != run.source_digest:
            raise GateError(["the bundle changed since it was ingested; resubmit it instead of reopening"])
        attempt = run.attempt + 1
        event = self._event(attempt, "reopened", actor.strip(), summary)
        if note and note.strip():
            event.detail["note"] = note.strip()
        run = run.model_copy(
            update={
                "state": S.INGESTED,
                "attempt": attempt,
                "mapping_edits": summary.mapping_edits,
                "reading_plan": result.plan,
                "report_digest": None,
                "link_sets": {},
                "link_set": None,
                "link_digest": None,
                "worked_examples": {},
                "description_sets": {},
                "language_digest": None,
                "item_sets": {},
                "reviews": {},
                "packages": {},
                "history": [*run.history, event],
            }
        )
        return self.store.commit(run, self._attempt_artifacts(run, summary))

    def cancel(self, run_id: str, actor: str, note: str | None = None) -> Run:
        run = self._load_for("cancel", run_id)
        return self.store.commit(self._move(run, S.CANCELLED, "cancelled", actor, note=note))

    # ------------------------------------------------------------------ helpers

    def _load_for(self, operation: str, run_id: str) -> Run:
        run = self.store.load(run_id)
        if run.state not in ALLOWED[operation]:
            allowed = ", ".join(next_operations(run.state)) or "nothing (the run is finished)"
            raise InvalidTransition(f"cannot {operation} a run that is {run.state.value}; next allowed: {allowed}")
        return run

    def _attempt_artifacts(self, run: Run, summary: IngestSummary) -> dict[str, BaseModel]:
        """A new attempt's Gate 1 artifacts: the summary, and the plan carried forward as its first version."""
        artifacts: dict[str, BaseModel] = {"ingest": summary}
        if run.reading_plan is not None:
            artifacts["plan-1"] = run.reading_plan
        return artifacts

    def _ingest(
        self, bundle: Path, edits: MappingEdits, strict: bool, plan: ReadingPlan | None = None
    ) -> tuple[IngestResult, IngestSummary]:
        # IngestError propagates: there is nothing to put in front of Gate 1.
        try:
            result = ingest(bundle, edits, strict_edits=strict, plan=plan)
        except EditError as exc:
            raise GateError(exc.problems) from exc
        ds = result.dataset
        summary = IngestSummary(
            dataset_id=ds.dataset_id,
            domain=ds.domain,
            adapter=ds.adapter,
            schema_version=ds.schema_version,
            source_digest=ds.source_digest,
            mapping_edits=result.edits,
            plan_digest=result.plan.digest() if result.plan is not None else None,
            episodes=len(ds.episodes),
            findings=result.findings,
            ok=result.ok,
        )
        return result, summary

    def _reread_result(
        self,
        run: Run,
        edits: MappingEdits,
        linked: bool = True,
        strict: bool = True,
        plan: ReadingPlan | None = None,
    ) -> tuple[IngestResult, IngestSummary]:
        """Read the run's bundle again with ``edits`` and the run's reading plan (or ``plan``)
        and, unless ``linked`` is False, the run's evidence links; if it is no longer the data
        on record, send the run back for revision."""
        proposed = plan is not None  # a plan being tried at Gate 1, not the one on record
        plan = plan or run.reading_plan
        try:
            result, summary = self._ingest(Path(run.bundle_path), edits, strict=strict, plan=plan)
        except IngestError as exc:
            if proposed and isinstance(exc, PlanNotExecutable):
                raise GateError([str(exc)]) from exc
            self._send_back(run, "data-unreadable", str(exc))
            raise DataChanged(f"the run's bundle can no longer be read: {exc}") from exc
        if result.dataset.source_digest != run.source_digest:
            self._send_back(run, "data-changed", "bundle content differs from the data on record")
            raise DataChanged("the bundle changed on disk since it was ingested; resubmit it for review")
        links = self._link_set(run) if linked else None
        if links is not None:
            apply_links(result.dataset, links, interpretation_digest(edits.digest(), summary.plan_digest))
        return result, summary

    def _reread(self, run: Run, edits: MappingEdits) -> IngestSummary:
        return self._reread_result(run, edits)[1]

    def _move(self, run: Run, state: RunState, kind: str, actor: str | None, **detail) -> Run:
        event = RunEvent(at=self.clock(), attempt=run.attempt, kind=kind, actor=actor, detail={k: v for k, v in detail.items() if v is not None},
                         code=code_stamp())
        return run.model_copy(update={"state": state, "history": [*run.history, event]})

    def _send_back(self, run: Run, kind: str, reason: str) -> None:
        self.store.commit(self._move(run, S.NEEDS_REVISION, kind, None, reason=reason))

    def _event(self, attempt: int, kind: str, actor: str | None, summary: IngestSummary) -> RunEvent:
        detail = {"episodes": summary.episodes, "source_digest": summary.source_digest, "findings": _finding_counts(summary)}
        if not summary.mapping_edits.is_empty():
            detail["changes"] = _edit_counts(summary.mapping_edits)
        return RunEvent(at=self.clock(), attempt=attempt, kind=kind, actor=actor, detail=detail, code=code_stamp())


def _decision_name(review_id: str) -> str:
    return "gate3-" + review_id.removeprefix("review-")


def _finding_counts(summary: IngestSummary) -> dict[str, int]:
    return {sev.value: sum(f.severity is sev for f in summary.findings) for sev in Severity}


def _edit_counts(edits: MappingEdits) -> dict[str, int]:
    counts = {name: len(value) for name, value in edits if isinstance(value, dict) and value}
    if edits.time_unit is not None:
        counts["time_unit"] = 1
    return counts
