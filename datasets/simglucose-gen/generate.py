"""Generate the simglucose type 1 diabetes bundle for TraceForge.

Runs in its own Python 3.11 venv (see requirements.txt); TraceForge never imports simglucose.

    python -I generate.py OUT_DIR [--patients all|N] [--days 2]

What it simulates (design: docs/research/simglucose-pilot.md, "Recommended generator design"):

* every one of simglucose's 30 virtual patients, 2 days from 2026-01-01 00:00, Dexcom sensor
  (3-minute readings), Insulet pump, fixed initial state;
* three meals a day, sized by body weight (grams per 70 kg: 45 / 70 / 80, times body weight / 70,
  times a seeded factor in [0.85, 1.15]) at seeded times on the 3-minute sensor grid;
* a declared plan per patient: the meals, and the insulin sized from them alone (a constant basal
  rate as simglucose's BBController sets it, and with each meal a bolus of grams / carb ratio,
  BBController's rule without its glucose-correction term), so no dose depends on a reading;
* three runs per patient, all with the same sensor-noise seed:
    base         the plan as declared;
    no-meal      the base run's insulin replayed with the day-2 lunch omitted (its bolus kept);
    no-bolus     the base run's insulin replayed with the day-2 lunch bolus omitted (the meal kept).
  Both alternatives are declared in variants.jsonl.

The loop is a thin minute-by-minute loop over simglucose's unmodified T1DPatient, CGMSensor and
InsulinPump (the pilot showed it reproduces simglucose's own loop to 6e-14 mg/dL). Events are
logged where they happen, never rebuilt from simglucose's averaged history columns.

Writes OUT_DIR/ (a TraceForge bundle): manifest.json, runs.jsonl, patients.jsonl, variants.jsonl;
generation-manifest.json (versions, seeds, parameters, file hashes); export/*.csv (the same runs as
flat tables, including the no-meal runs and per-minute glucose truth, for people and for Part B
training); and a copy of this folder's hand-written DATASHEET.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
import warnings
from datetime import datetime, timedelta
from importlib.metadata import version
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import simglucose  # noqa: E402
from simglucose.actuator.pump import InsulinPump  # noqa: E402
from simglucose.patient.t1dpatient import Action as PatientAction  # noqa: E402
from simglucose.patient.t1dpatient import T1DPatient  # noqa: E402
from simglucose.sensor.cgm import CGMSensor  # noqa: E402

GENERATOR_VERSION = "simglucose-bundle/1.1"  # 1.1: declared plan (carb-only boluses), both omission kinds declared
START = datetime(2026, 1, 1, 0, 0, 0)
SENSOR, PUMP = "Dexcom", "Insulet"
STEP = 3  # Dexcom sample time, min
DAY = 1440
CUTOFF_MIN = DAY + 11 * 60  # the observed window ends on day 2 at 11:00
MEALS = (  # name, earliest, latest (minutes after midnight), grams per 70 kg
    ("breakfast", 7 * 60, 8 * 60, 45.0),
    ("lunch", 12 * 60, 13 * 60, 70.0),
    ("dinner", 18 * 60, 19 * 60 + 30, 80.0),
)
SIZE_JITTER = (0.85, 1.15)
SENSOR_SEED0, MEAL_SEED0 = 1000, 2000
OMIT_DAY, OMIT_MEAL = 2, "lunch"
LOW_FLAG = 40.0  # mg/dL: an alternative going below this is flagged
TIR = (70.0, 180.0)


# ----------------------------------------------------------------------------- simulation

def meal_plan(patient_index: int, body_weight: float, days: int) -> list[dict]:
    rng = np.random.RandomState(MEAL_SEED0 + patient_index)
    plan = []
    for d in range(days):
        for name, lo, hi, per70 in MEALS:
            t = d * DAY + STEP * int(rng.randint(lo // STEP, hi // STEP + 1))
            grams = float(round(per70 * body_weight / 70.0 * rng.uniform(*SIZE_JITTER)))
            plan.append({"event_id": f"meal-d{d + 1}-{name}", "name": name, "day": d + 1, "t_min": t, "carbs_g": grams})
    return plan


class CarbOnly:
    """The declared plan's dosing: simglucose's basal-bolus rule without its correction term.

    basal = u2ss * BW / 6000 U/min (as BBController); bolus = meal grams / carb ratio (CR from
    simglucose's Quest.csv), given over the sensor interval after the meal's (as BBController
    times it). No glucose reading enters, so the doses depend on the meal plan only."""

    def __init__(self, name: str, params: pd.Series, carb_ratio: float):
        self.basal = float(params.u2ss) * float(params.BW) / 6000.0
        self.cr = float(carb_ratio)

    def __call__(self, k, cgm_obs, meal_rate):
        bolus_U = meal_rate * STEP / self.cr if meal_rate > 0 else 0.0
        return self.basal, bolus_U / STEP  # the simulator takes insulin as a rate, U/min


def simulate(name: str, sensor_seed: int, meals: list[dict], minutes: int, policy) -> dict:
    """One run. Insulin comes from ``policy(k, cgm_obs, meal_rate)`` once per sensor interval, as in
    simglucose's own loop. Returns per-minute truth, raw sensor readings, events and actions."""
    p = T1DPatient.withName(name)
    s = CGMSensor.withName(SENSOR, seed=sensor_seed)
    pump = InsulinPump.withName(PUMP)
    vg = float(p._params.Vg)
    meal_at = {m["t_min"]: m for m in meals}
    truth = [(0, float(p.observation.Gsub), float(p.state[3] / vg))]
    readings = [(0, float(s.measure(p)))]
    cgm_obs, meal_rate = readings[0][1], 0.0
    actions, boluses, eaten_by_meal = [], [], {}
    current_meal = None
    for k in range(minutes // STEP):
        t0 = int(round(p.t))
        basal, bolus = policy(k, cgm_obs, meal_rate)
        actions.append((float(basal), float(bolus)))
        rate = pump.basal(basal) + pump.bolus(bolus)  # U/min over the whole interval
        if bolus > 0:
            boluses.append({"t_min": t0, "t_end_min": t0 + STEP, "insulin_U": round(float(pump.bolus(bolus)) * STEP, 4)})
        cho_sum, cgm_sum = 0.0, 0.0
        for _ in range(STEP):
            t = int(round(p.t))
            m = meal_at.get(t)
            g = m["carbs_g"] if m else 0.0
            if m:
                current_meal = m["event_id"]
            before = p.planned_meal
            p.step(PatientAction(CHO=g, insulin=rate))
            eaten = before + g - p.planned_meal
            if eaten > 0 and current_meal:
                eaten_by_meal.setdefault(current_meal, []).append(t)
            cgm = float(s.measure(p))
            tau = t + 1
            truth.append((tau, float(p.observation.Gsub), float(p.state[3] / vg)))
            if tau % STEP == 0:
                readings.append((tau, cgm))
            cho_sum += g / STEP
            cgm_sum += cgm / STEP
        cgm_obs, meal_rate = cgm_sum, cho_sum  # what simglucose's environment hands its controller
    basal_rate = pump.basal(actions[0][0])
    return {"truth": truth, "readings": readings, "actions": actions, "boluses": boluses,
            "eating": {k: (v[0], v[-1] + 1) for k, v in eaten_by_meal.items()}, "basal_U_per_min": float(basal_rate),
            "sensor_min": float(s._params["min"]), "sensor_max": float(s._params["max"])}


# ----------------------------------------------------------------------------- outcomes

def day_outcomes(truth: list[tuple], day: int) -> dict:
    """The stated rule, on per-minute interstitial glucose of minutes [1440(d-1), 1440d)."""
    g = np.array([x[1] for x in truth if DAY * (day - 1) <= x[0] < DAY * day])
    low = g < TIR[0]
    episodes, run = 0, 0
    for v in low:
        run = run + 1 if v else 0
        if run == 15:
            episodes += 1
    return {
        "time_in_range_pct": round(float(((g >= TIR[0]) & (g <= TIR[1])).mean() * 100), 2),
        "minutes_below_70": int(low.sum()),
        "minutes_below_54": int((g < 54).sum()),
        "minutes_above_180": int((g > 180).sum()),
        "minutes_above_250": int((g > 250).sum()),
        "hypoglycaemia_episodes": episodes,
        "mean_glucose_mg_dl": round(float(g.mean()), 2),
        "min_glucose_mg_dl": round(float(g.min()), 2),
        "max_glucose_mg_dl": round(float(g.max()), 2),
    }


# ----------------------------------------------------------------------------- records

def iso(t_min: int) -> str:
    return (START + timedelta(minutes=t_min)).isoformat()


def build_record(run_id: str, kind: str, patient: dict, sim: dict, meals: list[dict], days: int, sensor_seed: int,
                 replay_of: str | None, omitted: str | None) -> dict:
    truth = {t: (gi, gp) for t, gi, gp in sim["truth"]}
    rows = []  # long format: one row per time and series, like a lab/vitals table
    for t, cgm in sim["readings"]:
        gi, gp = truth[t]
        clipped = cgm <= sim["sensor_min"] or cgm >= sim["sensor_max"]
        rows.append({"t_min": t, "time": iso(t), "series": "sensor_glucose", "value": round(cgm, 2), "unit": "mg/dL",
                     "clipped": clipped})
        rows.append({"t_min": t, "time": iso(t), "series": "interstitial_glucose", "value": round(gi, 2), "unit": "mg/dL"})
        rows.append({"t_min": t, "time": iso(t), "series": "plasma_glucose", "value": round(gp, 2), "unit": "mg/dL"})
    meal_rows = []
    for m in meals:
        start, end = sim["eating"].get(m["event_id"], (m["t_min"], m["t_min"] + math.ceil(m["carbs_g"] / 5)))
        meal_rows.append({"event_id": m["event_id"], "meal": m["name"], "day": m["day"], "t_min": m["t_min"],
                          "t_end_min": end, "time": iso(m["t_min"]), "carbs_g": m["carbs_g"]})
    bolus_rows = []
    for b in sim["boluses"]:
        # a bolus belongs to the meal whose sensor interval it follows
        meal = next((m for m in meals if m["t_min"] <= b["t_min"] - STEP < m["t_min"] + STEP), None)
        eid = meal["event_id"].replace("meal-", "bolus-") if meal else f"bolus-t{b['t_min']}"
        bolus_rows.append({"event_id": eid, "for_meal": meal["event_id"] if meal else None, "t_min": b["t_min"],
                           "t_end_min": b["t_end_min"], "time": iso(b["t_min"]), "insulin_U": b["insulin_U"]})
    minutes = DAY * days
    outcomes = []
    for d in range(1, days + 1):
        for name, value in day_outcomes(sim["truth"], d).items():
            outcomes.append({"name": f"day{d}_{name}", "value": value, "t_min": DAY * d if DAY * d <= minutes else minutes})
    gmin = min(x[1] for x in sim["truth"])
    clipped = sum(bool(r.get("clipped")) for r in rows)
    flags = []
    if gmin < LOW_FLAG:
        flags.append(f"interstitial glucose falls to {gmin:.1f} mg/dL (below {LOW_FLAG:g}); the model has no glucagon, so lows this deep are less believable")
    if clipped:
        flags.append(f"{clipped} sensor readings sit at the sensor's limit ({sim['sensor_min']:g} or {sim['sensor_max']:g} mg/dL)")
    setting = (
        f"A simulated person with type 1 diabetes (simglucose virtual patient {patient['patient_id']}, {patient['age_group']}) "
        f"over {days} days from {iso(0)}. A continuous glucose monitor ({SENSOR}) reads glucose every {STEP} minutes; "
        f"an insulin pump ({PUMP}) gives a constant basal rate and a bolus with each meal. The meals and insulin doses "
        f"are a plan declared in advance."
    )
    controller = ("declared plan: a constant basal rate, and with each planned meal a bolus of the meal's carbohydrate "
                  "divided by the carb ratio, given over the 3 minutes after the meal's first sensor interval"
                  if kind == "base" else f"replay: the meal and insulin plan of run {replay_of}, with {omitted} left out")
    return {
        "run_id": run_id,
        "patient_id": patient["patient_id"],
        "run_kind": kind,
        "replay_of": replay_of,
        "omitted_event_id": omitted,
        "setting": setting,
        "controller": controller,
        "sensor": SENSOR, "sensor_seed": sensor_seed, "pump": PUMP,
        "start_time": iso(0), "duration_min": minutes, "observed_until_min": CUTOFF_MIN,
        "basal": [{"event_id": "basal", "t_min": 0, "t_end_min": minutes, "rate_U_per_h": round(sim["basal_U_per_min"] * 60, 4)}],
        "readings": [r for r in rows if r["t_min"] <= CUTOFF_MIN],
        "readings_after_cutoff": [r for r in rows if r["t_min"] > CUTOFF_MIN],
        "meals": meal_rows,
        "boluses": bolus_rows,
        "outcomes": outcomes,
        "flags": flags,
    }


# ----------------------------------------------------------------------------- main

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--patients", default="all", help="'all' or the first N patients (for a quick check)")
    ap.add_argument("--days", type=int, default=2)
    a = ap.parse_args()
    params = pd.read_csv(Path(simglucose.__path__[0]) / "params" / "vpatient_params.csv")
    quest = pd.read_csv(Path(simglucose.__path__[0]) / "params" / "Quest.csv").set_index("Name")
    names = list(params.Name) if a.patients == "all" else list(params.Name)[: int(a.patients)]
    minutes = DAY * a.days
    out = a.out
    (out / "export").mkdir(parents=True, exist_ok=True)

    patients, patient_rows, records, variants, export_vars = [], [], [], [], []
    ex = {k: [] for k in ("runs", "cgm", "events", "glucose_truth", "outcomes")}
    tic = time.perf_counter()
    for name in names:
        i = int(params.index[params.Name == name][0])
        bw = float(params.BW[i])
        q = quest.loc[name]
        patient = {"patient_id": name, "age_group": name.split("#")[0], "age_years": int(q.Age),
                   "body_weight_kg": round(bw, 3), "carb_ratio_g_per_U": float(q.CR),
                   "correction_factor_mg_dl_per_U": round(float(q.CF), 4), "total_daily_insulin_U": round(float(q.TDI), 3)}
        patients.append(patient)
        # TraceForge's patient table: one attribute per list item (the CSV export keeps the flat row)
        patient_rows.append({"patient_id": name, "age_group": patient["age_group"], "attributes": [
            {"name": "age", "value": patient["age_years"], "unit": "years"},
            {"name": "body_weight", "value": patient["body_weight_kg"], "unit": "kg"},
            {"name": "carb_ratio", "value": patient["carb_ratio_g_per_U"], "unit": "g/U"},
            {"name": "correction_factor", "value": patient["correction_factor_mg_dl_per_U"], "unit": "mg/dL per U"},
            {"name": "total_daily_insulin", "value": patient["total_daily_insulin_U"], "unit": "U"},
        ]})
        meals = meal_plan(i, bw, a.days)
        seed = SENSOR_SEED0 + i
        tag = name.replace("#", "")
        base = simulate(name, seed, meals, minutes, CarbOnly(name, params.iloc[i], q.CR))
        lunch = next(m for m in meals if m["day"] == OMIT_DAY and m["name"] == OMIT_MEAL)
        bolus_id = lunch["event_id"].replace("meal-", "bolus-")
        base_rec = build_record(f"{tag}-base", "base", patient, base, meals, a.days, seed, None, None)
        bolus = next(b for b in base_rec["boluses"] if b["event_id"] == bolus_id)
        k_bolus = bolus["t_min"] // STEP
        acts = base["actions"]
        no_meal = simulate(name, seed, [m for m in meals if m is not lunch], minutes, lambda k, c, r: acts[k])
        edited = list(acts)
        edited[k_bolus] = (acts[k_bolus][0], 0.0)
        no_bolus = simulate(name, seed, meals, minutes, lambda k, c, r: edited[k])
        nm_rec = build_record(f"{tag}-no-meal", "no-meal", patient, no_meal, [m for m in meals if m is not lunch], a.days,
                              seed, base_rec["run_id"], lunch["event_id"])
        nb_rec = build_record(f"{tag}-no-bolus", "no-bolus", patient, no_bolus, meals, a.days, seed, base_rec["run_id"], bolus_id)
        # replay sanity: the no-bolus run keeps every other bolus of the base run
        assert [b["event_id"] for b in nb_rec["boluses"]] == [b["event_id"] for b in base_rec["boluses"] if b["event_id"] != bolus_id]
        # the plan's doses depend on the meals only: every bolus is its meal's grams / carb ratio
        for b in base_rec["boluses"]:
            grams = next(m["carbs_g"] for m in meals if m["event_id"] == b["for_meal"])
            assert abs(b["insulin_U"] - grams / float(q.CR)) < 1e-3, (b, grams)
        records += [base_rec, nm_rec, nb_rec]
        variants += [
            {"alternative_run_id": nm_rec["run_id"], "base_run_id": base_rec["run_id"], "omitted_event_id": lunch["event_id"],
             "omitted_kind": "meal", "held_fixed": "everything else, insulin replayed (the bolus is kept)"},
            {"alternative_run_id": nb_rec["run_id"], "base_run_id": base_rec["run_id"], "omitted_event_id": bolus_id,
             "omitted_kind": "bolus", "held_fixed": "everything else, insulin replayed (the meal is kept)"},
        ]
        export_vars += variants[-2:]
        for rec, sim in ((base_rec, base), (nm_rec, no_meal), (nb_rec, no_bolus)):
            rid = rec["run_id"]
            ex["runs"].append({k: rec[k] for k in ("run_id", "patient_id", "run_kind", "replay_of", "omitted_event_id", "sensor",
                                                   "sensor_seed", "pump", "start_time", "duration_min", "observed_until_min")}
                              | {"basal_U_per_h": rec["basal"][0]["rate_U_per_h"], "flags": " | ".join(rec["flags"])})
            for r in rec["readings"] + rec["readings_after_cutoff"]:
                if r["series"] == "sensor_glucose":
                    ex["cgm"].append({"run_id": rid, "t_min": r["t_min"], "time": r["time"],
                                      "sensor_glucose_mg_dl": r["value"], "clipped": r["clipped"]})
            for m in rec["meals"]:
                ex["events"].append({"event_id": m["event_id"], "run_id": rid, "kind": "meal", "role": "intervention", "t_min": m["t_min"],
                                     "t_end_min": m["t_end_min"], "time": m["time"], "amount": m["carbs_g"], "unit": "g"})
            for b in rec["boluses"]:
                ex["events"].append({"event_id": b["event_id"], "run_id": rid, "kind": "bolus", "role": "intervention", "t_min": b["t_min"],
                                     "t_end_min": b["t_end_min"], "time": b["time"], "amount": b["insulin_U"], "unit": "U"})
            for t, gi, gp in sim["truth"]:
                ex["glucose_truth"].append({"run_id": rid, "t_min": t, "interstitial_glucose_mg_dl": round(gi, 4),
                                            "plasma_glucose_mg_dl": round(gp, 4)})
            for o in rec["outcomes"]:
                ex["outcomes"].append({"run_id": rid, **o})
        print(f"{name}: 3 runs, {time.perf_counter() - tic:.0f} s so far", flush=True)

    def jsonl(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    jsonl(out / "runs.jsonl", records)
    jsonl(out / "patients.jsonl", patient_rows)
    jsonl(out / "variants.jsonl", variants)
    write_csv(out / "export" / "patients.csv", patients)
    write_csv(out / "export" / "variants.csv", export_vars)
    for k, rows in ex.items():
        write_csv(out / "export" / f"{k}.csv", rows)
    manifest = {
        "manifest_version": "1",
        "dataset_id": out.name,
        "domain": "health_simulation",
        "adapter": "simglucose",
        "description": "Simulated type 1 diabetes days from simglucose (UVA/Padova 2008 model reimplementation): CGM readings, "
                       "true glucose, meals and insulin, with matched runs that omit one bolus",
        "license": "MIT (simglucose, Copyright (c) 2017 Jinyu Xie); generated data released with TraceForge",
        "source_url": "https://github.com/jxx123/simglucose",
        "tables": [{"id": "runs", "path": "runs.jsonl"}, {"id": "patients", "path": "patients.jsonl"},
                   {"id": "variants", "path": "variants.jsonl"}],
        # The user's decision of 2026-11-23: glucose answers count within 5 mg/dL. The values are exact
        # simulator outputs, so this says what counts as "the same glucose", not sensor error.
        "answer_tolerances": [{"quantity": q, "unit": "mg/dL", "metric": "absolute", "absolute": 5.0}
                              for q in ("sensor_glucose", "interstitial_glucose", "plasma_glucose")],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name not in ("generation-manifest.json", "DATASHEET.md"))
    gen = {
        "generator": GENERATOR_VERSION,
        "command": " ".join(["python", "-I", "generate.py", *sys.argv[1:]]),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("simglucose", "numpy", "scipy", "pandas", "setuptools", "gym")},
        "parameters": {
            "start": iso(0), "days": a.days, "sensor": SENSOR, "sample_time_min": STEP, "pump": PUMP,
            "controller": "declared plan, carb-only bolus: meal grams / CR (simglucose Quest.csv) starting one sensor interval "
                          "after the meal; basal u2ss * BW / 6000 U/min (as simglucose's BBController, without its correction term)",
            "initial_state": "fixed (random_init_bg=False)",
            "observed_until_min": CUTOFF_MIN,
            "meals": [{"name": n, "earliest_min": lo, "latest_min": hi, "grams_per_70kg": g} for n, lo, hi, g in MEALS],
            "meal_size": "grams_per_70kg * body_weight_kg / 70 * uniform(0.85, 1.15), rounded to 1 g; time uniform on the 3-min grid",
            "omitted": {"day": OMIT_DAY, "meal": OMIT_MEAL},
            "low_flag_mg_dl": LOW_FLAG,
            "outcome_rule": "per day, per-minute interstitial glucose: time in range 70-180 mg/dL (inclusive), minutes below 70 / 54, "
                            "above 180 / 250, hypoglycaemia episode = 15 consecutive minutes below 70, mean / min / max",
        },
        "seeds": {"sensor_seed": f"{SENSOR_SEED0} + patient index (0-29)", "meal_seed": f"{MEAL_SEED0} + patient index",
                  "per_patient": {p["patient_id"]: {"sensor_seed": SENSOR_SEED0 + i, "meal_seed": MEAL_SEED0 + i}
                                  for i, p in ((int(params.index[params.Name == p['patient_id']][0]), p) for p in patients)}},
        "counts": {"patients": len(patients), "runs_read_by_traceforge": len(records), "runs_exported": len(ex["runs"]),
                   "variants_declared": len(variants)},
        "runtime_s": round(time.perf_counter() - tic, 1),
        "files": {p.relative_to(out).as_posix(): sha256(p) for p in files},
    }
    (out / "generation-manifest.json").write_text(json.dumps(gen, indent=2) + "\n", encoding="utf-8")
    sheet = Path(__file__).resolve().parent / "DATASHEET.md"
    if sheet.is_file():
        (out / "DATASHEET.md").write_text(sheet.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"wrote {out}: {len(patients)} patients, {len(records)} runs for TraceForge, {len(ex['runs'])} exported, "
          f"{time.perf_counter() - tic:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
