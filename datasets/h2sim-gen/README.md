# h2sim: a simulated Unitree H2 event-log dataset for TraceForge

Makes `bundles/h2-sim-events/`, the humanoid robot dataset released with TraceForge under CC BY 4.0
(see `bundles/README.md`).

A scripted Unitree H2 does pick-and-place on a shelf in MuJoCo. Each run is recorded as a **robot log**
(events with start and end times, plus object positions every 0.25 s), not a joint-angle stream. That
gives TraceForge a dataset shaped unlike SimPhysQA and simglucose: timed events from several actors
(two arms, the head, objects) that overlap, read through TraceForge's `timestamped` time model.

## Layout

| Path | What |
|---|---|
| `h2sim/scene.py` | Unitree's H2 model, pelvis fixed in place (a virtual crane), palm points, shelf, bins, objects |
| `h2sim/robot.py` | PD control with gravity compensation (Unitree's xr_teleoperate gains), palm IK with mink |
| `h2sim/episode.py` | One run: per-arm scripts as coroutines, event rules on the simulator's state, readings |
| `h2sim/bundle.py` | Writes `runs.jsonl`, `scenes.jsonl`, `variants.jsonl`, `manifest.json` |
| `plans/h2-sim-events.json` | Hand-written TraceForge reading plan for the bundle |
| `scripts/day1_check.py` | Joint order, holding a pose, reach |
| `scripts/generate.py` | Builds a bundle from a seeded grid of scenarios |
| `scripts/run_traceforge.py` | Runs a bundle through TraceForge up to a draft package (template description, no LLM) |
| `vendor/unitree_mujoco` | Sparse copy of Unitree's simulator repo (H2 model only), commit 1eb6642 of 2026-09-07 |

It runs in its own Python 3.14 venv in this folder (`requirements.txt` pins the versions used):

```powershell
# one-time
py -3.14 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt

# the released dataset (seeded, so a rerun writes the same data)
.venv/Scripts/python.exe scripts/generate.py ../../bundles/h2-sim-events --scenarios 120

# from the traceforge repository root, with TraceForge's own venv
.venv/Scripts/python.exe datasets/h2sim-gen/scripts/run_traceforge.py bundles/h2-sim-events RUNS_DIR
```

## What a run contains

- **Scenario:** one or both arms each move an object (cup, block or a heavier can) into the bin on their side.
  Factors: objects, start positions, whether the second arm starts late, a firm or weak grip, and a scheduled
  push on one wrist during the carry.
- **Events:**
  - From the script: `reach`, `descend`, `hand_close`, `lift`, `transport`, `hand_open`, `retreat`, `head_tilt`, `head_turn`.
  - From rules on the simulator's state: `lifted_off`, `slip`, `falls`, `comes_to_rest` (bin, shelf or floor), `contact` (arm touching furniture or an object), `grasp_missed`, `timeout`.
  - Scheduled: `external_push`.
- **Readings:** each object's position every 0.25 s. Palm positions are off on purpose (`READ_PALMS`): they would outnumber everything else.
- **Outcome:** objects in their target bin, and success or fail.
- **Re-runs:** every run whose push happened gets a re-run with the push left out. It has the same seed, so it is identical up to the push (checked).

## Simplifications (state them in the datasheet)

- **No balance:** the body is fixed in place.
- **No hands:** the model has none. A grasp is a "top grasp": when the hand closes with the palm within 3 cm of the object's axis and less than 5 cm above its top, the object follows the palm until the hand opens or the grip slips.
- **Slips follow rules:** a weak grip slips when a push moves the arm off its path, or spontaneously, with a seeded chance of 35%.
- **High shelf:** the arms only reach about 0.58 m from shoulders at 1.68 m, so the shelf top is at 1.25 m.
- **Joint order:** Unitree's model stores the head joints before the arms. Joints are always looked up by name.
- **Licence:** `unitree_mujoco` is BSD 3-Clause (Unitree Robotics); its licence is kept in `vendor/unitree_mujoco/LICENSE`. The dataset holds only logs, no model files, and is released under CC BY 4.0. The generator code is MIT, like the rest of TraceForge.
