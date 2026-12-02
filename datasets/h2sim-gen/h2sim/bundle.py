"""Write episode logs as a TraceForge bundle: a robot log, not a sensor stream.

  runs.jsonl    one record per run: its start time and its log, a list of rows that are either events
                (with start and end) or readings (palm and object positions every READ_EVERY s)
  scenes.jsonl    one row per run: the scenario's settings and its outcome (joined to runs by run_id)
  variants.jsonl  re-runs of a scenario with its scheduled push left out (alternative, of, omitted)
  manifest.json

Times are clock times (ISO 8601), as a real robot log would have them; TraceForge reads them as
seconds since each run's first timestamp.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

from h2sim.episode import EpisodeLog

KINDS = {"left_arm": "arm", "right_arm": "arm", "head": "head", "robot": "robot",
         "shelf": "furniture", "right_bin": "bin", "left_bin": "bin", "floor": "floor"}


def _kind(name: str) -> str:
    return KINDS.get(name, "object")


def _step(t: float) -> str:
    return f"t{int(round(t * 1000)):05d}"


def log_rows(log: EpisodeLog, start: datetime) -> list[dict]:
    at = lambda t: (start + timedelta(milliseconds=round(t * 1000))).isoformat(timespec="milliseconds")  # noqa: E731
    rows = []
    for e in log.events:
        row = {"time": at(e.start), "step": _step(e.start), "row": "event", "actor": e.actor, "actor_kind": _kind(e.actor)}
        if e.obj:
            row |= {"object": e.obj, "object_kind": _kind(e.obj)}
        if e.end is not None and e.end > e.start:
            row |= {"end_time": at(e.end), "end_step": _step(e.end)}
        if e.scheduled:  # a scheduled intervention: read by its own rule, so it can be left out of a re-run
            row |= {"intervention": e.id, "intervention_type": e.type}
        else:
            row |= {"event": e.id, "type": e.type}
        rows.append(row)
    for r in log.readings:
        rows.append({"time": at(r.t), "step": _step(r.t), "row": "reading", "entity": r.entity, "entity_kind": _kind(r.entity),
                     "quantity": r.quantity, "value": r.value, "unit": r.unit})
    rows.sort(key=lambda r: (r["time"], r["row"], r.get("event") or r.get("intervention") or r.get("entity", ""), r.get("quantity", "")))
    return rows


def scene_row(log: EpisodeLog, split: str) -> dict:
    s = log.spec
    jobs = {j.side: j for j in s.jobs}
    row = {
        "run_id": s.run_id, "scenario": s.scenario, "split": split, "seed": s.seed,
        "task": "both_arms" if len(s.jobs) == 2 else "one_arm", "grip": s.grip,
        "push_arm": s.push[0] if s.push else None, "push_at_s": s.push[1] if s.push else None,
        "objects": "; ".join(f"{p.name} {p.shape} {p.mass} kg at ({p.x}, {p.y})" for p in s.props),
    }
    for side in ("right", "left"):
        j = jobs.get(side)
        row |= {f"{side}_object": j.prop if j else None, f"{side}_bin": j.bin if j else None, f"{side}_delay_s": j.delay if j else None}
    row |= {"objects_in_target_bin": log.in_target, "result": log.result, "duration_s": log.duration}
    return row


FORMAT = "h2sim-bundle/1.0"


def write_bundle(root: Path, runs: list[tuple[EpisodeLog, str, datetime]], variants: list[tuple[str, str, str]],
                 generation: dict, dataset_id: str = "h2-sim-events") -> Path:
    """runs: (log, split, clock time the run started); variants: (alternative run, base run, omitted event id)."""
    root.mkdir(parents=True, exist_ok=False)
    with (root / "runs.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for log, _, start in runs:
            rec = {"run_id": log.spec.run_id, "scenario": log.spec.scenario, "started_at": start.isoformat(), "log": log_rows(log, start)}
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
    _jsonl(root / "scenes.jsonl", [scene_row(log, split) for log, split, _ in runs])
    _jsonl(root / "variants.jsonl", [{"alternative": a, "of": b, "omitted": o} for a, b, o in variants])
    manifest = {
        "manifest_version": "1", "dataset_id": dataset_id, "domain": "humanoid_simulation", "adapter": "h2sim",
        "description": "Simulated Unitree H2 humanoid (body fixed in place) doing scripted pick-and-place on a shelf in "
                       "MuJoCo: a robot log of events and object positions per run, with re-runs that leave out a scheduled push",
        "license": "Generated data released with TraceForge; robot model from unitree_mujoco (BSD 3-Clause, Unitree Robotics), not included",
        "source_url": "https://github.com/unitreerobotics/unitree_mujoco",
        "tables": [{"id": "runs", "path": "runs.jsonl"}, {"id": "scenes", "path": "scenes.jsonl"},
                   {"id": "variants", "path": "variants.jsonl"}],
        # The user's decision of 2026-11-23: positions count within 5 mm, the robot's aiming noise;
        # event times and counts stay exact.
        "answer_tolerances": [{"quantity": q, "unit": "m", "metric": "absolute", "absolute": 0.005}
                              for q in ("position_x", "position_y", "position_z")],
    }
    (root / "generation-manifest.json").write_text(json.dumps({"generator": FORMAT, **generation}, indent=1), encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return root


def _jsonl(path: Path, rows: list[dict]) -> None:
    """JSON lines, so numbers stay numbers (a CSV would turn the outcome counts into text)."""
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
