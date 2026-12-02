"""Stage 2: turn the family contracts into the Capability Report shown at Gate 2."""

from __future__ import annotations

from collections import Counter
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from traceforge.capability.contracts import CONTRACTS, Context, Family, Kind
from traceforge.trace.model import Severity, TraceDataset
from traceforge.trace.validate import validate_dataset

# 0.2.0: timestamped futures, the freeze's event order, text readings not counted as askable, the
# counterfactual prefix compared strictly before the intervention (and its first difference named)
CHECKER_VERSION = "0.2.0"


class Status(StrEnum):
    SUPPORTED = "supported"
    DEGRADED = "supported_with_caveats"
    UNSUPPORTED = "not_supported"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RequirementResult(_Strict):
    id: str
    kind: Kind
    description: str
    evaluated: int  # episodes it was checked on
    passed: int
    example_failure: str | None = None  # "<episode id>: <detail>"
    unlock: str | None = None  # present only when it failed somewhere


class FamilyVerdict(_Strict):
    family: Family
    status: Status
    eligible_episodes: int
    total_episodes: int
    eligible_episode_ids: list[str]  # what a Gate 2 approval of this family covers
    summary: str
    requirements: list[RequirementResult]
    caveats: list[str]  # "<text> (n episodes)"
    unlock: list[str]


class CapabilityReport(_Strict):
    dataset_id: str
    domain: str
    checker_version: str = CHECKER_VERSION
    total_episodes: int
    reserved_alternatives: int  # alternative runs kept as private evidence, not hosted as episodes
    families: list[FamilyVerdict]


class NotReadyForGate2(Exception):
    """The dataset still has structural errors that Gate 1 must resolve."""


def build_report(dataset: TraceDataset) -> CapabilityReport:
    errors = [f for f in validate_dataset(dataset) if f.severity is Severity.ERROR]
    if errors:
        raise NotReadyForGate2(f"{len(errors)} structural errors, e.g. {errors[0].message}")
    ctx = Context(dataset)
    hosts = [e for e in dataset.episodes if e.id not in ctx.reserved]
    families = [_verdict(family, reqs, hosts, ctx) for family, reqs in CONTRACTS.items()]
    return CapabilityReport(
        dataset_id=dataset.dataset_id,
        domain=dataset.domain,
        total_episodes=len(hosts),
        reserved_alternatives=len(ctx.reserved),
        families=families,
    )


def _verdict(family: Family, reqs, hosts, ctx: Context) -> FamilyVerdict:
    required = [r for r in reqs if r.kind is Kind.REQUIRED]
    quality = [r for r in reqs if r.kind is Kind.QUALITY]
    tallies = {r.id: [0, 0, None] for r in reqs}  # evaluated, passed, example failure
    caveats: Counter[str] = Counter()
    eligible = []

    def run(req, ep):
        check = req.test(ep, ctx)
        tally = tallies[req.id]
        tally[0] += 1
        if check.passed:
            tally[1] += 1
        elif tally[2] is None:
            tally[2] = f"{ep.id}: {check.detail}"
        return check

    for ep in hosts:
        checks = []
        for req in required:  # stop at the first missing requirement: later ones assume it
            checks.append(run(req, ep))
            if not checks[-1].passed:
                break
        if all(c.passed for c in checks):
            eligible.append(ep)
            checks += [run(req, ep) for req in quality]
            caveats.update(c.caveat for c in checks if c.caveat)

    quality_failed = any(tallies[r.id][1] < tallies[r.id][0] for r in quality)
    if not eligible:
        status = Status.UNSUPPORTED
    elif quality_failed:
        status = Status.DEGRADED
    else:
        status = Status.SUPPORTED

    results = []
    for r in reqs:
        evaluated, passed, example = tallies[r.id]
        failed = passed < evaluated
        results.append(
            RequirementResult(
                id=r.id,
                kind=r.kind,
                description=r.description,
                evaluated=evaluated,
                passed=passed,
                example_failure=example,
                unlock=r.unlock if failed else None,
            )
        )
    unlock = [res.unlock for res in results if res.unlock]
    return FamilyVerdict(
        family=family,
        status=status,
        eligible_episodes=len(eligible),
        total_episodes=len(hosts),
        eligible_episode_ids=[e.id for e in eligible],
        summary=_summary(status, len(eligible), len(hosts), results),
        requirements=results,
        caveats=[f"{text} ({n} episodes)" for text, n in caveats.most_common()],
        unlock=unlock,
    )


def _summary(status: Status, eligible: int, total: int, results: list[RequirementResult]) -> str:
    if status is Status.UNSUPPORTED:
        first = next(r for r in results if r.kind is Kind.REQUIRED and r.passed < r.evaluated)
        return f"Not supported: no episode meets '{first.id}'."
    scope = "every episode" if eligible == total else f"{eligible} of {total} episodes"
    if status is Status.SUPPORTED:
        return f"Supported on {scope}."
    weak = [r.id for r in results if r.kind is Kind.QUALITY and r.passed < r.evaluated]
    return f"Supported with caveats on {scope}; weaker on: {', '.join(weak)}."
