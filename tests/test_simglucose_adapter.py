"""The simglucose adapter, its hand-written reading plan, and what the agent tools let out.

A small bundle in the generator's format is built here by hand (no simglucose needed): one
patient, a base run following a declared plan, and two alternatives that each leave out one
planned event after the observed window (the lunch, its bolus kept; the lunch bolus, its meal kept)."""

import json
import re
from pathlib import Path

from traceforge.adapters import get_adapter
from traceforge.capability import build_report
from traceforge.ingest import MappingEdits, load_bundle
from traceforge.ingest.agent_tools import BundleTools
from traceforge.ingest.plan import ReadingPlan
from traceforge.ingest.plan_reader import execute, unread_fields
from traceforge.ingest.plan_score import compare
from traceforge.trace import EventRole, Severity, validate_dataset

PLAN = Path(__file__).parent / "fixtures" / "plans" / "simglucose-t1d.json"
CUTOFF, END = 60, 120  # minutes
LUNCH_T, BOLUS_T = 72, 75
CR = 10.0  # carb ratio, g/U: every planned bolus is its meal's grams / CR
MEALS = [{"event_id": "meal-d1-breakfast", "meal": "breakfast", "day": 1, "t_min": 30, "t_end_min": 39,
          "time": "2026-01-01T00:30:00", "carbs_g": 45.0},
         {"event_id": "meal-d1-lunch", "meal": "lunch", "day": 1, "t_min": LUNCH_T, "t_end_min": 86,
          "time": "2026-01-01T01:12:00", "carbs_g": 70.0}]
BOLUSES = [{"event_id": "bolus-d1-breakfast", "for_meal": "meal-d1-breakfast", "t_min": 33, "t_end_min": 36,
            "time": "2026-01-01T00:33:00", "insulin_U": 4.5},
           {"event_id": "bolus-d1-lunch", "for_meal": "meal-d1-lunch", "t_min": BOLUS_T, "t_end_min": BOLUS_T + 3,
            "time": "2026-01-01T01:15:00", "insulin_U": 7.0}]
OMITTED = {"no-meal": "meal-d1-lunch", "no-bolus": "bolus-d1-lunch"}


def _readings(run_kind: str) -> list[dict]:
    rows = []
    for t in range(0, END + 1, 3):
        g = 121.37 + t / 10 + (t % 7) / 100  # never a round number, so no glucose value looks like a time or a count
        if run_kind == "no-bolus" and t > BOLUS_T:
            g += 5.0
        if run_kind == "no-meal" and t > LUNCH_T:
            g -= 4.0
        for series, v in (("sensor_glucose", g + 1.37), ("interstitial_glucose", g), ("plasma_glucose", g + 0.51)):
            row = {"t_min": t, "time": f"2026-01-01T{t // 60:02d}:{t % 60:02d}:00", "series": series, "value": round(v, 2),
                   "unit": "mg/dL"}
            if series == "sensor_glucose":
                row["clipped"] = False
            rows.append(row)
    return rows


def _run(run_kind: str) -> dict:
    rows = _readings(run_kind)
    omitted = OMITTED.get(run_kind)
    return {
        "run_id": f"adult001-{run_kind}", "patient_id": "adult#001", "run_kind": run_kind,
        "replay_of": None if run_kind == "base" else "adult001-base", "omitted_event_id": omitted,
        "setting": "A simulated person over two hours.", "controller": "declared plan" if run_kind == "base" else "replay",
        "sensor": "Dexcom", "sensor_seed": 1010, "pump": "Insulet", "start_time": "2026-01-01T00:00:00",
        "duration_min": END, "observed_until_min": CUTOFF,
        "basal": [{"event_id": "basal", "t_min": 0, "t_end_min": END, "rate_U_per_h": 1.2675}],
        "readings": [r for r in rows if r["t_min"] <= CUTOFF],
        "readings_after_cutoff": [r for r in rows if r["t_min"] > CUTOFF],
        "meals": [m for m in MEALS if m["event_id"] != omitted],
        "boluses": [b for b in BOLUSES if b["event_id"] != omitted],
        "outcomes": [{"name": "day1_time_in_range_pct", "value": 100.0, "t_min": END},
                     {"name": "day1_hypoglycaemia_episodes", "value": 0, "t_min": END}],
        "flags": ["interstitial glucose falls to 38.0 mg/dL (below 40); the model has no glucagon"] if run_kind == "no-meal" else [],
    }


def make_bundle(root: Path) -> Path:
    root.mkdir()
    runs = [_run("base"), _run("no-meal"), _run("no-bolus")]
    patients = [{"patient_id": "adult#001", "age_group": "adult", "attributes": [
        {"name": "age", "value": 61, "unit": "years"}, {"name": "body_weight", "value": 102.32, "unit": "kg"},
        {"name": "carb_ratio", "value": CR, "unit": "g/U"}]}]
    variants = [{"alternative_run_id": f"adult001-{k}", "base_run_id": "adult001-base", "omitted_event_id": v,
                 "omitted_kind": k.removeprefix("no-"), "held_fixed": "everything else, insulin replayed"} for k, v in OMITTED.items()]
    for name, rows in (("runs", runs), ("patients", patients), ("variants", variants)):
        (root / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    manifest = {"manifest_version": "1", "dataset_id": "sg", "domain": "health_simulation", "adapter": "simglucose",
                "tables": [{"id": t, "path": f"{t}.jsonl"} for t in ("runs", "patients", "variants")]}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _gold(tmp_path):
    b = load_bundle(make_bundle(tmp_path / "sg"))
    return b, get_adapter("simglucose").map(b, MappingEdits())


def test_maps_runs_to_episodes(tmp_path):
    _, ds = _gold(tmp_path)
    assert [f for f in validate_dataset(ds) if f.severity is Severity.ERROR] == []
    base, no_meal, no_bolus = ds.episodes
    assert base.time_unit == "min" and base.declared_cutoff_step_id == str(CUTOFF)
    assert len(base.steps) == END // 3 + 1 and [s.index for s in base.steps] == list(range(len(base.steps)))
    series = {o.quantity for o in base.observations if o.step_id}
    assert series == {"sensor_glucose", "interstitial_glucose", "plasma_glucose"}
    assert {o.quantity for o in base.observations if not o.step_id} == {"age", "body_weight", "carb_ratio"}
    roles = {e.type: (e.role, e.scheduled) for e in base.events}
    assert roles == {"basal_rate": (EventRole.CONTROL, True), "meal": (EventRole.INTERVENTION, True),
                     "bolus": (EventRole.INTERVENTION, True)}
    assert (no_meal.variant_of.of_episode_id, no_meal.variant_of.omitted_intervention_id) == (base.id, "meal-d1-lunch")
    assert (no_bolus.variant_of.of_episode_id, no_bolus.variant_of.omitted_intervention_id) == (base.id, "bolus-d1-lunch")
    assert base.metadata["description_focus"] == [{"entity": "adult#001", "quantity": "interstitial_glucose"}]
    # the joined patient row is part of the cited record, so pointers resolve against it
    assert ds.sources["record:adult001-base"].data["attributes"][1]["value"] == 102.32
    assert [(f.code, f.episode_id) for f in ds.findings] == [("severe-low", "adult001-no-meal")]


def test_all_five_families_supported_with_both_omission_kinds(tmp_path):
    _, ds = _gold(tmp_path)
    report = build_report(ds)
    assert {f.family.value: f.status.value for f in report.families} == {
        "direct": "supported", "predictive": "supported", "counterfactual": "supported",
        "explanation": "supported", "clarification": "supported"}
    assert report.reserved_alternatives == 2
    cf = next(f for f in report.families if f.family.value == "counterfactual")
    assert next(r for r in cf.requirements if r.id == "prefix-matches").passed == 1


def test_freeze_seals_the_future_and_the_plan_reveals_no_reading(tmp_path):
    from test_items import build, of

    from traceforge.capability import Family

    _, ds = _gold(tmp_path)
    items, (_, _, _, views, _) = build(ds)
    view = views["adult001-base"].episode
    full = next(e for e in ds.episodes if e.id == "adult001-base")
    assert max(s.t for s in view.steps) == CUTOFF  # readings after the observed window are private
    assert all(o.step_id is None or float(o.step_id) <= CUTOFF for o in view.observations)
    assert not any(o.step_id is not None for o in view.outcomes)  # both outcomes sit at the end of the day
    # what the view shows after the cutoff is the declared plan only, and every planned dose is grams / CR
    after = [e for e in view.events if (e.t_end or e.t_start) > CUTOFF]
    assert {e.id for e in after} == {"basal", "meal-d1-lunch", "bolus-d1-lunch"} and all(e.scheduled for e in after)
    grams = {e.id: e.parameters[0].value for e in full.events if e.type == "meal"}
    assert all(e.parameters[0].value == grams[e.id.replace("bolus-", "meal-")] / CR for e in full.events if e.type == "bolus")
    for family in Family:
        assert of(items, family), family
    omitted = {i.private.derivation["omitted_intervention_id"] for i in of(items, Family.COUNTERFACTUAL)}
    assert omitted <= {"meal-d1-lunch", "bolus-d1-lunch"} and omitted


def test_hand_plan_reproduces_the_adapter(tmp_path):
    b, gold = _gold(tmp_path)
    plan = ReadingPlan.model_validate_json(PLAN.read_text(encoding="utf-8"))
    assert unread_fields(b, plan) == []
    s = compare(gold, execute(b, plan))
    assert s["episodes"]["gold"] == s["episodes"]["pred"] == s["episodes"]["aligned"] == 3
    assert set(s["episode_fields"].values()) == {"3/3"}
    for kind in ("steps", "observations", "events_core", "events_full", "outcomes", "entities"):
        assert s["facts"][kind]["precision"] == s["facts"][kind]["recall"] == 1.0, kind
    num, den = s["observation_pointers_same"].split("/")
    assert num == den and int(den) > 0
    assert s["errors"] == 0 and s["verdicts_match"] == s["families"] == 5


def test_shapes_tier_hides_glucose_values(tmp_path):
    b, _ = _gold(tmp_path)
    values = {str(r["value"]) for run in b.tables["runs"] for k in ("readings", "readings_after_cutoff") for r in run[k]}
    tools = {t.name: t for t in BundleTools(b, "shapes").tools()}
    seen = "\n".join([
        tools["overview"].run(None), tools["structure"].run(None), tools["fields"].run("runs"),
        tools["sample"].run("runs 0"), tools["values"].run("runs /readings/*/value"),
        tools["values"].run("runs /readings_after_cutoff/*/value"), tools["try_plan"].run(PLAN.read_text(encoding="utf-8")),
        tools["time"].run("runs /readings/*/value"),  # not a time axis, so no range (stage1-tools/1.1)
    ])
    assert not set(re.findall(r"\d+\.\d+", seen)) & values
    assert '"interstitial_glucose"' in tools["values"].run("runs /readings/*/series")  # category names stay visible
