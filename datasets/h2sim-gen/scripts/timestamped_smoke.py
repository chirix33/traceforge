"""Does TraceForge's 'timestamped' time model work end to end? A tiny H2-style event log, read with a
hand-written reading plan, pushed through Gate 1, the capability report, Gate 2, freeze, the template
description, event language, items and a draft package. Nothing here is the real generator.

Run from the traceforge repository root:
  .venv/Scripts/python.exe datasets/h2sim-gen/scripts/timestamped_smoke.py OUT_DIR
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # the traceforge repository
sys.path.insert(0, str(ROOT / "src"))

from traceforge.describe import DescribeOptions  # noqa: E402
from traceforge.ingest import ReadingPlan, ingest  # noqa: E402
from traceforge.run import Action, Gate1Request, Gate2Request, Pipeline, RunStore  # noqa: E402
from traceforge.run.models import FamilyApproval  # noqa: E402

BY = "h2sim smoke test"
T0 = datetime(2026, 11, 22, 9, 0, 0, tzinfo=UTC)

# One pick-and-place: (event, type, actor, object, start s, end s, palm height at start, m)
SCRIPT = [
    ("reach", "reach", "right_arm", "cup", 0.0, 1.3, 1.41),
    ("close", "hand_close", "right_arm", "cup", 1.3, 1.6, 1.31),
    ("lift", "lift", "right_arm", "cup", 1.6, 2.4, 1.31),
    ("look", "head_turn", "head", "bin", 1.8, 2.6, None),
    ("move", "transport", "right_arm", "cup", 2.4, 3.9, 1.39),
    ("open", "hand_open", "right_arm", "cup", 3.9, 4.2, 1.36),
    ("retreat", "retreat", "right_arm", "none", 4.2, 5.0, 1.36),
]


def write_bundle(root: Path, n: int = 6) -> Path:
    root.mkdir(parents=True)
    rows = []
    for k in range(n):
        start = T0 + timedelta(minutes=10 * k)
        shift = 0.1 * k  # each episode a little slower
        outcome = "fail" if k == n - 1 else "success"
        for ev, typ, actor, obj, s, e, z in SCRIPT:
            if outcome == "fail" and ev in ("open", "retreat"):
                continue  # last episode drops the cup during transport
            ts = start + timedelta(seconds=s * (1 + shift))
            te = start + timedelta(seconds=e * (1 + shift))
            rows.append({
                "episode": f"ep{k:02d}", "split": "test", "event": ev, "type": typ, "actor": actor, "object": obj,
                "start_step": f"{ev}-start", "start_time": ts.isoformat(), "end_step": f"{ev}-end", "end_time": te.isoformat(),
                "start_s": f"{s * (1 + shift):.3f}", "end_s": f"{e * (1 + shift):.3f}",
                "palm_height_m": "" if z is None else f"{z + 0.01 * k:.3f}", "outcome": outcome,
            })
    with (root / "events.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    manifest = {"manifest_version": "1", "dataset_id": "h2-smoke", "domain": "humanoid_simulation",
                "tables": [{"id": "events", "path": "events.csv"}]}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


PLAN = {
    "records": {"table": "events", "id": ""},
    "episodes": {"key": "episode", "time_model": "timestamped", "split": "split"},
    "entities": [
        {"each": "", "id": "actor", "kind": {"const": "robot_part"}, "name": "actor"},
        {"each": "", "id": "object", "kind": {"const": "object"}, "name": "object"},
    ],
    "steps": [
        {"each": "", "id": "start_step", "timestamp": "start_time"},
        {"each": "", "id": "end_step", "timestamp": "end_time"},
    ],
    "observations": [
        {"each": "", "entity": "actor", "quantity": {"const": "palm_height"}, "value": "palm_height_m",
         "unit": {"const": "m"}, "step": "start_step"},
    ],
    "events": [
        {"each": "", "id": "event", "type": "type", "label": "type", "entities": ["actor", "object"],
         "step": "start_step", "end_step": "end_step"},
    ],
    "outcomes": [{"each": "", "name": {"const": "task"}, "value": "outcome"}],
    "ignored": {},
}


def continuous_plan() -> dict:
    """The fallback: the same event log, with times as seconds from the episode's start."""
    plan = json.loads(json.dumps(PLAN))
    plan["episodes"].update(time_model="continuous", time_unit="s")
    plan["steps"] = [{"each": "", "id": "start_step", "t": "start_s"}, {"each": "", "id": "end_step", "t": "end_s"}]
    return plan


def main(out: Path, mode: str = "timestamped") -> None:
    bundle = write_bundle(out / "bundle")
    plan = ReadingPlan.model_validate(PLAN if mode == "timestamped" else continuous_plan())
    p = Pipeline(RunStore(out / "runs"))
    run = p.start(bundle, actor=BY, plan=plan)
    ds = ingest(bundle, plan=plan).dataset if "plan" in ingest.__code__.co_varnames else None
    print("ingest:", run.state.value, "| episodes", len(ds.episodes) if ds else "?",
          "| time models", dict(Counter(e.time_model.value for e in ds.episodes)) if ds else "?")
    run = p.gate1(run.id, Gate1Request(action=Action.APPROVE, decided_by=BY, review_digest=run.review_digest))
    run, report, digest = p.build_report(run.id)
    print("capability report:")
    for v in report.families:
        failed = [r.id for r in v.requirements if r.passed < r.evaluated]
        print(f"  {v.family.value:15s} {v.status:25s} failed: {failed}")
    approvals = [FamilyApproval(family=v.family,
                                acknowledged_weaknesses=[r.id for r in v.requirements if r.kind == "quality" and r.passed < r.evaluated],
                                acknowledged_caveats=bool(getattr(v, "caveats", None)) or v.status == "supported_with_caveats")
                 for v in report.families if v.status in ("supported", "supported_with_caveats")]
    if not approvals:
        print("no family supported; stopping")
        return
    run = p.gate2(run.id, Gate2Request(action=Action.APPROVE, decided_by=BY, report_digest=digest, families=approvals))
    run = p.freeze(run.id, actor=BY)
    plan_, views = p.frozen(run.id)
    print("freeze:", run.state.value, "| public views", len(views))
    run, layer = p.language(run.id, actor=BY)
    some = next(iter(p.composed(run.id).values()))
    print("event language sample (first episode):")
    for u in ([some.summary] if some.summary else []) + some.units[:10]:
        print("   ", u.text[:170])
    run, described = p.describe(run.id, DescribeOptions(provider="template", model="template-v1"), actor=BY)
    print("describe (template):", Counter(e.status for e in described.episodes.values()))
    run, items = p.items(run.id, next(iter(p.descriptions(run.id))), actor=BY)
    print("items:", Counter(i.family.value for i in items.items), "| skipped", Counter(k.reason[:70] for k in items.skipped))
    seen = set()
    for it in items.items:
        if it.family in seen:
            continue
        seen.add(it.family)
        print("   ", it.family.value, it.kind, "| Q:", json.dumps(it.public.model_dump(mode="json"))[:300])
        print("      A:", json.dumps(it.private.model_dump(mode="json"))[:200])
    run, package, folder = p.package(run.id, next(iter(run.item_sets)), draft=True, actor=BY)
    print("draft package:", package.package_id, folder)


if __name__ == "__main__":
    main(Path(sys.argv[1]), *(sys.argv[2:3] or ["timestamped"]))
