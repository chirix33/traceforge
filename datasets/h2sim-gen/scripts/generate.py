"""Generate the H2 simulation event-log bundle.

  .venv/Scripts/python.exe scripts/generate.py OUT_DIR [--scenarios N] [--seed S]

Every scenario is one base run. A scenario with a scheduled push also gets a re-run with the push left out
(same seed, so identical up to the push): a matched "what if" pair. Every fourth scenario is in the test split.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from h2sim.bundle import write_bundle  # noqa: E402
from h2sim.episode import EpisodeSpec, Job, run_episode  # noqa: E402
from h2sim.scene import Prop  # noqa: E402

SHAPES = {  # name: (shape, size, mass kg)
    "cup": ("cylinder", (0.030, 0.045), 0.15),
    "block": ("box", (0.025, 0.025), 0.10),
    "can": ("cylinder", (0.033, 0.045), 0.30),  # as tall as the cup, twice as heavy
}
X = (0.34, 0.38)
Y = (0.05, 0.10)  # distance from the middle, on the arm's own side
DELAYS = (0.0, 0.4, 0.8)
LOG_START = datetime(2026, 11, 23, 9, 0, tzinfo=UTC)


def scenario(i: int, rng: np.random.Generator) -> EpisodeSpec:
    both = rng.random() < 0.4
    sides = ["right", "left"] if both else [str(rng.choice(["right", "left"]))]
    names = list(rng.choice(list(SHAPES), size=len(sides), replace=False))
    props, jobs = [], []
    for k, (side, name) in enumerate(zip(sides, names)):
        shape, size, mass = SHAPES[name]
        y = float(rng.choice(Y)) * (-1 if side == "right" else 1)
        props.append(Prop(name, shape, size, mass, float(rng.choice(X)), y))
        jobs.append(Job(side, name, f"{side}_bin", delay=float(rng.choice(DELAYS)) if k else 0.0))
    grip = "weak" if rng.random() < 0.4 else "firm"
    push = (str(rng.choice(sides)), round(float(rng.uniform(2.6, 3.4)), 2)) if rng.random() < 0.4 else None
    return EpisodeSpec(f"run-{i:03d}", f"scene-{i:03d}", int(rng.integers(1_000_000)), tuple(props), tuple(jobs), grip, push)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--scenarios", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261123)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    runs, variants, t = [], [], time.time()
    for i in range(a.scenarios):
        spec = scenario(i, rng)
        split = "test" if i % 4 == 3 else "train"
        start = LOG_START + timedelta(minutes=2 * i)
        log = run_episode(spec)
        runs.append((log, split, start))
        if any(e.id == "push" for e in log.events):  # the push happened (a run can end before its scheduled time)
            alt = run_episode(replace(spec, run_id=f"{spec.run_id}-nopush", push=None))
            runs.append((alt, split, start + timedelta(hours=8)))
            variants.append((alt.spec.run_id, spec.run_id, "push"))
        if (i + 1) % 20 == 0:
            print(f"{i + 1} scenarios, {len(runs)} runs, {time.time() - t:.0f} s", flush=True)
    import mink
    import mujoco

    from h2sim import episode as E
    generation = {
        "command": "h2sim/.venv/Scripts/python.exe h2sim/scripts/generate.py " + " ".join(sys.argv[1:]),
        "python": sys.version.split()[0],
        "packages": {"mujoco": mujoco.__version__, "mink": getattr(mink, "__version__", "1.4.0"), "numpy": np.__version__},
        "robot_model": "unitree_mujoco unitree_robots/h2, commit 1eb6642 (2026-09-07), floating base removed",
        "parameters": {
            "scenarios": a.scenarios, "seed": a.seed, "log_start": LOG_START.isoformat(), "test_split": "every fourth scenario",
            "objects": {k: {"shape": v[0], "size_m": v[1], "mass_kg": v[2]} for k, v in SHAPES.items()},
            "start_x_m": X, "start_abs_y_m": Y, "second_arm_delays_s": DELAYS,
            "p_both_arms": 0.4, "p_weak_grip": 0.4, "p_push": 0.4, "push_onset_s": [2.6, 3.4],
            "push_force_N": E.PUSH_FORCE, "push_duration_s": E.PUSH_TIME, "aim_noise_m": E.AIM_NOISE,
            "grasp_radius_m": E.GRASP_RADIUS, "grasp_height_m": E.GRASP_HEIGHT, "spontaneous_slip": E.SPONTANEOUS_SLIP,
            "slip_error_rad": E.SLIP_ERROR, "readings_every_s": E.READ_EVERY, "max_run_s": E.MAX_T,
        },
    }
    write_bundle(a.out, runs, variants, generation)
    base = [log for log, _, _ in runs if not log.spec.run_id.endswith("-nopush")]
    events = Counter(e.type for log, _, _ in runs for e in log.events)
    summary = {
        "runs": len(runs), "scenarios": len(base), "re-runs without the push": len(variants),
        "results (base runs)": dict(Counter(log.result for log in base)),
        "push changed the result": sum(1 for alt, b, _ in variants
                                       if next(l for l, _, _ in runs if l.spec.run_id == alt).result
                                       != next(l for l, _, _ in runs if l.spec.run_id == b).result),
        "events per run (mean)": round(sum(events.values()) / len(runs), 1),
        "event types": dict(events.most_common()),
        "readings": sum(len(log.readings) for log, _, _ in runs),
        "seconds": round(time.time() - t),
    }
    (a.out / "generation-summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
