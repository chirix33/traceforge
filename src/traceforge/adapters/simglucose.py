"""simglucose adapter: simulated type 1 diabetes days (bundle format simglucose-bundle/1.0).

The bundle is made by ``datasets/simglucose-gen/generate.py`` from simglucose, an open-source
Python reimplementation of the UVA/Padova 2008 type 1 diabetes model (github.com/jxx123/simglucose).
Tables:

* ``runs``     one record per simulated run: a long table of readings (time, series, value, unit)
               split into the observed window (``readings``) and the rest (``readings_after_cutoff``),
               the basal rate, meals, boluses and per-day outcomes;
* ``patients`` one row per virtual patient (``attributes``: age, body weight, carb ratio, ...),
               joined to each run by ``patient_id``;
* ``variants`` alternative run -> base run and the meal or bolus it leaves out.

Each run follows a plan declared in advance: the meals, a constant basal rate, and with each meal
a bolus sized from its carbohydrate alone, so no dose depends on a reading.

Mapping (health terms live here and in the vocabulary only, never in the core):

  run                               -> Episode (time model CONTINUOUS, minutes)
  readings + readings_after_cutoff  -> Steps (one per time) and Observations bound by JSON pointer;
                                       the last observed reading is the declared cutoff
  patient attributes                -> static Observations of the patient entity
  basal                             -> Event, role CONTROL, scheduled (a declared pump setting)
  meals                             -> Events, role INTERVENTION, scheduled (planned meals; eating
                                       runs at 5 g/min until t_end)
  boluses                           -> Events, role INTERVENTION, scheduled (planned doses)
  outcomes                          -> Outcomes at the end of each day (gold: the generator's stated rule)
  variants row                      -> Episode.variant_of

Pointers and ids follow what a reading plan produces for the same bundle (the hand plan in
tests/fixtures/plans/simglucose-t1d.json reproduces this adapter), so a Stage 1 reading can be
scored against it fact by fact.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

from traceforge.trace.model import (
    Entity,
    Episode,
    Event,
    EventRole,
    Finding,
    Observation,
    Outcome,
    Pointer,
    Quantity,
    Severity,
    Source,
    Step,
    TimeModel,
    TraceDataset,
    VariantLink,
)

if TYPE_CHECKING:
    from traceforge.ingest.edits import MappingEdits
    from traceforge.ingest.loader import LoadedBundle

RUNS_TABLE, PATIENTS_TABLE, VARIANTS_TABLE = "runs", "patients", "variants"
JOIN_KEY = "patient_id"
READING_LISTS = (("readings", True), ("readings_after_cutoff", False))  # (list, inside the observed window)
ENTITY_KIND = "patient"
FOCUS_SERIES = "interstitial_glucose"  # the private ground truth for prediction (user decision 2026-11-22)
VOCABULARY = {
    "patient": "person with type 1 diabetes (simulated)",
    "sensor_glucose": "glucose reported by the continuous glucose monitor",
    "interstitial_glucose": "true glucose under the skin (what the sensor measures)",
    "plasma_glucose": "true blood plasma glucose",
    "meal": "meal (carbohydrate eaten)",
    "bolus": "insulin bolus",
    "basal_rate": "basal insulin rate",
}
# event lists: (list, type, role, scheduled, parameter name, value field, unit, label field)
EVENT_LISTS = (
    ("basal", "basal_rate", EventRole.CONTROL, True, "basal_rate", "rate_U_per_h", "U/h", None),
    ("meals", "meal", EventRole.INTERVENTION, True, "carbohydrate", "carbs_g", "g", "meal"),
    ("boluses", "bolus", EventRole.INTERVENTION, True, "insulin", "insulin_U", "U", None),
)


class SimglucoseAdapter:
    name = "simglucose"
    domain = "health_simulation"

    def map(self, bundle: LoadedBundle, edits: MappingEdits) -> TraceDataset:
        # Every Gate 1 edit this source can need is representable on the trace,
        # so the core applies them after mapping; nothing to consult here.
        findings: list[Finding] = []
        tables = bundle.tables
        if RUNS_TABLE not in tables:
            raise ValueError(f"simglucose adapter needs a {RUNS_TABLE!r} table")
        patients: dict[Any, tuple[int, dict]] = {}
        for i, row in enumerate(tables.get(PATIENTS_TABLE) or []):
            patients.setdefault(row.get(JOIN_KEY), (i, row))
        variants = self._variants(tables.get(VARIANTS_TABLE), findings)

        sources: dict[str, Source] = {}
        episodes: list[Episode] = []
        seen: set[str] = set()
        for i, run in enumerate(tables[RUNS_TABLE]):
            rid = str(run.get("run_id"))
            if rid in seen:
                findings.append(_f(Severity.ERROR, "duplicate-run", f"run {rid!r} appears twice; the later one was not read", rid))
                continue
            seen.add(rid)
            data = dict(run)
            origins = [bundle.row_origin(RUNS_TABLE, i)]
            hit = patients.get(run.get(JOIN_KEY))
            if hit is None:
                findings.append(_f(Severity.ERROR, "unknown-patient", f"no patients row has {JOIN_KEY} = {run.get(JOIN_KEY)!r}", rid))
            else:
                keys = [k for k in hit[1] if k != JOIN_KEY]
                for k in keys:
                    data.setdefault(k, hit[1][k])  # merged by top-level key, as a reading plan's join merges it
                origins.append(bundle.row_origin(PATIENTS_TABLE, hit[0], keys))
            sid = f"record:{rid}"
            sources[sid] = Source(id=sid, media_type="application/json", data=data, license=bundle.manifest.license, origins=origins)
            episodes.append(self._episode(rid, sid, data, findings))

        known = {e.id for e in episodes}
        for ep in episodes:
            if ep.id in variants:
                base, omitted = variants[ep.id]
                if base in known:
                    ep.variant_of = VariantLink(of_episode_id=base, omitted_intervention_id=omitted)
                else:
                    findings.append(_f(Severity.ERROR, "bad-variant", f"the base run {base!r} of variant {ep.id!r} was not read", ep.id))
        return TraceDataset(
            dataset_id=bundle.manifest.dataset_id,
            domain=self.domain,
            adapter=self.name,
            vocabulary=dict(VOCABULARY),
            sources=sources,
            episodes=episodes,
            findings=findings,
        )

    def _variants(self, rows: list[dict] | None, findings: list[Finding]) -> dict[str, tuple[str, str]]:
        out: dict[str, tuple[str, str]] = {}
        for i, row in enumerate(rows or []):
            alt, base, omitted = row.get("alternative_run_id"), row.get("base_run_id"), row.get("omitted_event_id")
            if alt is None or base is None or omitted is None:
                findings.append(_f(Severity.WARNING, "bad-variant-row", f"variants row {i} lacks an alternative, base or omitted id"))
            else:
                out[str(alt)] = (str(base), str(omitted))
        return out

    def _episode(self, rid: str, sid: str, data: dict[str, Any], findings: list[Finding]) -> Episode:
        def ptr(path: str) -> list[Pointer]:
            return [Pointer(source_id=sid, kind="json_pointer", path=path)]

        patient = str(data.get(JOIN_KEY))
        entities = [Entity(id=patient, kind=ENTITY_KIND)]
        observations: list[Observation] = []
        for j, a in enumerate(data.get("attributes") or []):
            observations.append(Observation(
                id=f"/attributes/{j}", entity_id=patient, quantity=a["name"], value=a["value"], unit=a.get("unit"),
                evidence=ptr(f"/attributes/{j}/value"),
            ))

        steps: dict[str, Step] = {}
        observed: list[float] = []
        for name, inside in READING_LISTS:
            for j, r in enumerate(data.get(name) or []):
                step_id = str(r["t_min"])
                steps.setdefault(step_id, Step(id=step_id, index=-1, t=float(r["t_min"]), timestamp=_ts(r.get("time"))))
                if inside:
                    observed.append(float(r["t_min"]))
                observations.append(Observation(
                    id=f"/{name}/{j}", entity_id=patient, quantity=r["series"], value=r["value"], unit=r.get("unit"),
                    step_id=step_id, evidence=ptr(f"/{name}/{j}/value"),
                ))
        ordered = sorted(steps.values(), key=lambda s: s.t)
        ordered = [s.model_copy(update={"index": i}) for i, s in enumerate(ordered)]
        cutoff = str(int(max(observed))) if observed else None
        if observed and max(observed) != data.get("observed_until_min"):
            findings.append(_f(Severity.WARNING, "cutoff-mismatch",
                               f"last observed reading is at {max(observed):g} min but observed_until_min is "
                               f"{data.get('observed_until_min')}", rid))

        events: list[Event] = []
        for name, etype, role, scheduled, pname, field, unit, label in EVENT_LISTS:
            for j, e in enumerate(data.get(name) or []):
                events.append(Event(
                    id=str(e["event_id"]), type=etype, label=e.get(label) if label else None, role=role, entity_ids=[patient],
                    t_start=float(e["t_min"]), t_end=float(e["t_end_min"]),
                    parameters=[Quantity(name=pname, value=e[field], unit=unit)], scheduled=scheduled,
                    evidence=ptr(f"/{name}/{j}"),
                ))

        outcomes = [
            Outcome(id=f"/outcomes/{j}", name=o["name"], value=o["value"], step_id=str(o["t_min"]), evidence=ptr(f"/outcomes/{j}/value"))
            for j, o in enumerate(data.get("outcomes") or [])
        ]
        for flag in data.get("flags") or []:
            code = "severe-low" if "below" in flag else "sensor-limit"
            findings.append(_f(Severity.WARNING, code, flag, rid))

        return Episode(
            id=rid,
            time_model=TimeModel.CONTINUOUS,
            time_unit="min",
            source_ids=[sid],
            entities=entities,
            steps=ordered,
            observations=observations,
            events=events,
            outcomes=outcomes,
            declared_cutoff_step_id=cutoff,
            metadata={
                "run_kind": data.get("run_kind"),
                "replay_of": data.get("replay_of"),
                "sensor": data.get("sensor"),
                "sensor_seed": data.get("sensor_seed"),
                "pump": data.get("pump"),
                "start_time": data.get("start_time"),
                "context": {k: data[k] for k in ("setting", "controller") if data.get(k)},
                "description_focus": [{"entity": patient, "quantity": FOCUS_SERIES}],
            },
        )


def _ts(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value)) if value else None
    except ValueError:
        return None


def _f(severity: Severity, code: str, message: str, episode_id: str | None = None) -> Finding:
    return Finding(severity=severity, code=code, message=message, episode_id=episode_id)
