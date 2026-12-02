"""Gate rules as pure functions: request + what was shown -> decision, or GateError.

No storage or state here, so the rules can be tested exhaustively and the web
layer can call them unchanged.
"""

from __future__ import annotations

import hashlib
import hmac
from datetime import datetime
from fractions import Fraction

from traceforge.capability.contracts import Family, Kind
from traceforge.capability.report import CapabilityReport, FamilyVerdict, Status
from traceforge.review.models import ATTESTATION, MAPPING_ERROR, MATERIAL_ERROR_LIMIT, FamilyResult, ReviewRequest, Route
from traceforge.run.models import (
    Action,
    ApprovedFamily,
    Gate1Decision,
    Gate1Request,
    Gate2Decision,
    Gate2Request,
    Gate3Decision,
    Gate3Request,
    IngestSummary,
    Weakness,
)
from traceforge.trace.model import Severity


class GateError(ValueError):
    """The request cannot be accepted. ``problems`` lists every reason at once."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


def report_digest(report: CapabilityReport) -> str:
    return hashlib.sha256(report.model_dump_json().encode()).hexdigest()


def weaknesses(verdict: FamilyVerdict) -> list[Weakness]:
    """The family's quality requirements that failed on at least one eligible episode."""
    return [
        Weakness(id=r.id, description=r.description, example_failure=r.example_failure)
        for r in verdict.requirements
        if r.kind is Kind.QUALITY and r.passed < r.evaluated
    ]


def _common(action: Action, note: str | None, problems: list[str]) -> None:
    if action is Action.REVISE and not note:
        problems.append("a revision request needs a note saying what to change")


def decide_gate1(summary: IngestSummary, request: Gate1Request, now: datetime) -> Gate1Decision:
    problems: list[str] = []
    if request.review_digest != summary.review_digest:
        problems.append("the data or its mapping edits changed since they were shown for review; review the current version")
    if request.action is Action.APPROVE and not summary.ok:
        errors = [f for f in summary.findings if f.severity is Severity.ERROR]
        problems.append(f"cannot approve: {len(errors)} errors must be fixed first, e.g. {errors[0].message}")
    _common(request.action, request.note, problems)
    if problems:
        raise GateError(problems)
    return Gate1Decision(
        action=request.action,
        decided_by=request.decided_by,
        decided_at=now,
        note=request.note,
        dataset_id=summary.dataset_id,
        adapter=summary.adapter,
        schema_version=summary.schema_version,
        source_digest=summary.source_digest,
        mapping_edits=summary.mapping_edits,
        plan_digest=summary.plan_digest,
        review_digest=summary.review_digest,
        warnings_shown=sum(f.severity is Severity.WARNING for f in summary.findings),
    )


def decide_gate2(
    report: CapabilityReport,
    digest: str,
    source_digest: str,
    mapping_digest: str,
    request: Gate2Request,
    now: datetime,
) -> Gate2Decision:
    problems: list[str] = []
    if request.report_digest != digest:
        problems.append("the capability report changed since it was shown; review the current report")
    _common(request.action, request.note, problems)

    verdicts = {v.family: v for v in report.families}
    available = [f for f, v in verdicts.items() if v.status is not Status.UNSUPPORTED]
    unavailable = [f for f, v in verdicts.items() if v.status is Status.UNSUPPORTED]
    approved: list[ApprovedFamily] = []

    if request.action is Action.APPROVE:
        if not request.families:
            problems.append("approve at least one QA family, or choose revise or cancel")
        seen = set()
        for choice in request.families:
            fam = choice.family
            if fam in seen:
                problems.append(f"{fam.value} is listed twice")
                continue
            seen.add(fam)
            verdict = verdicts[fam]
            if verdict.status is Status.UNSUPPORTED:
                problems.append(f"{fam.value} is not supported by this data and cannot be approved ({verdict.summary})")
                continue
            weak = weaknesses(verdict)
            weak_ids = {w.id for w in weak}
            given = set(choice.acknowledged_weaknesses)
            missing, unknown = sorted(weak_ids - given), sorted(given - weak_ids)
            if missing:
                problems.append(f"{fam.value}: acknowledge these weaknesses to approve it: {', '.join(missing)}")
            if unknown:
                problems.append(f"{fam.value}: {', '.join(unknown)} are not weaknesses of this family")
            if verdict.caveats and not choice.acknowledged_caveats:
                problems.append(f"{fam.value}: acknowledge its caveats to approve it: " + "; ".join(verdict.caveats))
            if not verdict.caveats and choice.acknowledged_caveats:
                problems.append(f"{fam.value} has no caveats to acknowledge")
            approved.append(
                ApprovedFamily(
                    family=fam,
                    status=verdict.status,
                    eligible_episode_ids=verdict.eligible_episode_ids,
                    weaknesses=weak,
                    caveats=verdict.caveats,
                )
            )
    elif request.families:
        problems.append(f"families can only be given with approve, not {request.action.value}")

    if problems:
        raise GateError(problems)
    chosen = {a.family for a in approved}
    return Gate2Decision(
        action=request.action,
        decided_by=request.decided_by,
        decided_at=now,
        note=request.note,
        dataset_id=report.dataset_id,
        source_digest=source_digest,
        mapping_digest=mapping_digest,
        report_digest=digest,
        checker_version=report.checker_version,
        approved=approved,
        declined=[f for f in available if f not in chosen] if request.action is Action.APPROVE else [],
        unavailable=unavailable,
    )


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _family_result(sample, errors: list[str], regenerated: set[Family], demoted: set[Family]) -> FamilyResult:
    n = len(sample.sampled)
    rate = Fraction(len(errors), n)
    share = f"{len(errors)} of {n} sampled items have material errors"
    if sample.family in demoted:
        outcome, reason = "demoted", f"{share}; the family was already demoted in an earlier review of this attempt"
    elif rate <= MATERIAL_ERROR_LIMIT:
        outcome, reason = "passed", share + (f"; those {len(errors)} items are dropped" if errors else "")
    elif sample.family in regenerated:
        outcome, reason = "demoted", f"{share}, more than {float(MATERIAL_ERROR_LIMIT):.0%}, after its one regeneration"
    else:
        outcome = "regenerate"
        reason = (
            f"{share}, more than {float(MATERIAL_ERROR_LIMIT):.0%}; it is not packaged from this item set but may be "
            "regenerated once (another LLM's descriptions, or after a repair) and reviewed again"
        )
    return FamilyResult(
        family=sample.family,
        population=sample.population,
        sampled=n,
        material_errors=len(errors),
        error_rate=float(rate),
        outcome=outcome,
        dropped=errors,
        reason=reason,
    )


def decide_gate3(
    review: ReviewRequest,
    packet_digest: str,
    request: Gate3Request,
    regenerated: set[Family],
    demoted: set[Family],
    now: datetime,
) -> Gate3Decision:
    """Judge one review packet. ``packet_digest`` is the packet as rebuilt now; ``regenerated``
    and ``demoted`` are the families earlier reviews of this attempt sent for regeneration or
    demoted (G3: one regeneration per family, then demotion)."""
    problems: list[str] = []
    if request.review_id != review.review_id:
        problems.append(f"these judgments are for review {request.review_id}, not {review.review_id}")
    if packet_digest != review.packet_digest:
        problems.append("the items changed since the packet was made; withdraw this review and request a new one")
    elif request.packet_digest != review.packet_digest:
        problems.append("these judgments are for a different packet than the one sent for this review")

    if review.route is Route.DESIGNATED:
        if not request.token:
            problems.append("a designated review needs the token sent with the packet")
        elif review.token_sha256 is None or not hmac.compare_digest(token_digest(request.token), review.token_sha256):
            problems.append("the review token is not valid for this review")
        elif review.expires_at is not None and now > review.expires_at:
            problems.append(f"the review link expired at {review.expires_at:%Y-%m-%d %H:%M} UTC; withdraw this review and request a new one")
        if request.attestation:
            problems.append("the attestation is for self-attested reviews; a designated reviewer decides as themself")
    else:
        if request.token:
            problems.append("a self-attested review has no token")
        if not request.attestation:
            problems.append(f'a self-attested decision needs the attestation ticked: "{ATTESTATION}"')

    sampled = review.sampled_ids()
    given = [j.item_id for j in request.judgments]
    duplicates = sorted({i for i in given if given.count(i) > 1})
    unknown = sorted(set(given) - set(sampled))
    missing = [i for i in sampled if i not in set(given)]
    if duplicates:
        problems.append(f"judged more than once: {', '.join(duplicates)}")
    if unknown:
        problems.append(f"not in this packet: {', '.join(unknown)}")
    if missing:
        problems.append(f"{len(missing)} of {len(sampled)} items are not judged yet, e.g. {', '.join(missing[:3])}")
    for j in request.judgments:
        flagged = sorted(k for k, v in j.criteria.items() if v == "material_error")
        if j.judgment == "acceptable" and (flagged or j.categories):
            problems.append(f"{j.item_id}: judged acceptable but lists " + ("material errors on " + ", ".join(flagged) if flagged else "error categories"))
        if j.judgment == "material_error" and (not j.categories or not j.note):
            problems.append(f"{j.item_id}: a material error needs at least one error category and a note saying what is wrong")
    if problems:
        raise GateError(problems)

    errors = {j.item_id for j in request.judgments if j.judgment == "material_error"}
    families = [_family_result(s, [i for i in s.sampled if i in errors], regenerated, demoted) for s in review.samples]
    mapping = [j.item_id for j in request.judgments if MAPPING_ERROR in j.categories]
    if mapping:
        outcome = "back-to-gate1"
    elif any(f.outcome == "passed" for f in families):
        outcome = "packageable"
    else:
        outcome = "nothing-passed"
    order = {item_id: n for n, item_id in enumerate(sampled)}
    return Gate3Decision(
        route=review.route,
        decided_by=request.decided_by,
        reviewer=review.reviewer,
        attestation=ATTESTATION if review.route is Route.SELF_ATTESTED else None,
        decided_at=now,
        note=request.note,
        review_id=review.review_id,
        item_set_id=review.item_set_id,
        item_set_digest=review.item_set_digest,
        packet_digest=review.packet_digest,
        rubric_version=review.rubric_version,
        judgments=sorted(request.judgments, key=lambda j: order[j.item_id]),
        families=families,
        mapping_errors=mapping,
        outcome=outcome,
    )
