"""Push an H2 bundle through TraceForge with the hand-written reading plan, up to items and a draft package,
using the template description (no LLM). Prints findings, the capability report and the questions built.

  .venv/Scripts/python.exe datasets/h2sim-gen/scripts/run_traceforge.py BUNDLE RUNS_DIR   (from traceforge/)
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # the traceforge repository
sys.path.insert(0, str(ROOT / "src"))

from traceforge.capability import Status  # noqa: E402
from traceforge.describe import DescribeOptions  # noqa: E402
from traceforge.ingest import ReadingPlan  # noqa: E402
from traceforge.items import ItemOptions  # noqa: E402
from traceforge.run import Action, Gate1Request, Gate2Request, Pipeline, RunStore  # noqa: E402
from traceforge.run.gates import weaknesses  # noqa: E402
from traceforge.run.models import FamilyApproval, IngestSummary  # noqa: E402

BY = "h2sim pilot check"
PLAN = ROOT / "h2sim" / "plans" / "h2-sim-events.json"


def main(bundle: Path, runs: Path) -> None:
    plan = ReadingPlan.model_validate_json(PLAN.read_text(encoding="utf-8"))
    p = Pipeline(RunStore(runs))
    run = p.start(bundle, actor=BY, plan=plan)
    summary = p.store.read_artifact(run, "ingest", IngestSummary)
    print("ingest:", run.state.value)
    for f in summary.findings if hasattr(summary, "findings") else []:
        print(f"   {f.severity.value:7s} {f.code}: {f.message[:150]}")
    run = p.gate1(run.id, Gate1Request(action=Action.APPROVE, decided_by=BY, review_digest=run.review_digest))
    run, report, digest = p.build_report(run.id)
    print("capability report:")
    for v in report.families:
        reqs = "; ".join(f"{r.id} {r.passed}/{r.evaluated}" for r in v.requirements if r.passed < r.evaluated)
        print(f"   {v.family.value:15s} {v.status.value:25s} {reqs}")
        for c in v.caveats:
            print(f"      caveat: {c}")
    approvals = [FamilyApproval(family=v.family, acknowledged_weaknesses=[w.id for w in weaknesses(v)], acknowledged_caveats=bool(v.caveats))
                 for v in report.families if v.status is not Status.UNSUPPORTED]
    run = p.gate2(run.id, Gate2Request(action=Action.APPROVE, decided_by=BY, report_digest=digest, families=approvals))
    run = p.freeze(run.id, actor=BY)
    run, _ = p.language(run.id, actor=BY)
    run, described = p.describe(run.id, DescribeOptions(provider="template", model="template-v1"), actor=BY)
    sid = next(iter(p.descriptions(run.id)))
    for label, opts in (("default (1 per family per episode)", None), ("up to 10 per family per episode", ItemOptions(max_per_episode=10))):
        run, items = p.items(run.id, sid, opts, actor=BY)
        print(f"items, {label}: {len(items.items)}")
        print("   by family/kind:", dict(Counter(f"{i.family.value}/{i.kind}" for i in items.items)))
        print("   skipped:", dict(Counter(f"{s.family.value}: {s.reason[:90]}" for s in items.skipped)))
    shown = set()
    for i in items.items:
        if i.kind in shown:
            continue
        shown.add(i.kind)
        print(f"\n[{i.family.value}/{i.kind}] {i.public.question}\n   -> {i.private.answer_text}")
    run, package, folder = p.package(run.id, next(iter(run.item_sets)), draft=True, actor=BY)
    print("\ndraft package:", folder)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
