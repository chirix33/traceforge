"""h2sim adapter: a simulated Unitree H2 humanoid's robot log (bundle format h2sim-bundle/1.0).

The bundle is made by ``h2sim/scripts/generate.py`` (project root): the H2 model from Unitree's
unitree_mujoco, its body fixed in place, doing scripted pick-and-place on a shelf in MuJoCo.
Tables:

* ``runs``      one record per run: its start time and ``log``, a list of rows that are either
                events (start and end clock times, step ids, the actor and the object) or readings
                (an object's position along one axis, every 0.25 s);
* ``scenes``    one row per run: the scenario's settings and its outcome, joined by ``run_id``;
* ``variants``  a re-run -> the run it re-runs and the scheduled push it leaves out.

Mapping (robot terms live here and in the vocabulary only, never in the core):

  run                      -> Episode (time model TIMESTAMPED: clock times, read as seconds since the
                              run's first one); no declared cutoff (the generator declares none)
  log row with step, time  -> Step (and end_step, end_time); index = time order
  reading row              -> Observation (entity, quantity, value, unit) at its step, JSON pointer to the value
  event row                -> Event, role OCCURRENCE, between its start and end steps (a point event has no end)
  push row (intervention)  -> Event, role INTERVENTION, scheduled (declared before the run)
  actors, objects, places  -> Entities, with the kinds the log gives
  scene outcome fields     -> Outcomes objects_in_target_bin (a count) and result, with no step
  scene settings           -> episode context (task, grip, objects)
  variants row             -> Episode.variant_of

Pointers and ids follow what a reading plan produces for the same bundle (the hand plan in
tests/fixtures/plans/h2-sim-events.json reproduces this adapter), so a Stage 1 reading can be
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

RUNS_TABLE, SCENES_TABLE, VARIANTS_TABLE = "runs", "scenes", "variants"
JOIN_KEY = "run_id"
CONTEXT_FIELDS = ("task", "grip", "objects")
OUTCOME_FIELDS = ("objects_in_target_bin", "result")
# (row field for the id, field for the type, role, scheduled): ordinary events, then scheduled pushes
EVENT_FIELDS = (("event", "type", EventRole.OCCURRENCE, False), ("intervention", "intervention_type", EventRole.INTERVENTION, True))
VOCABULARY = {
    "reach": "arm moves its palm above the object",
    "descend": "arm lowers its palm onto the object's top",
    "hand_close": "hand closes",
    "hand_open": "hand opens",
    "lift": "arm lifts",
    "transport": "arm carries toward the bin",
    "retreat": "arm moves back to its rest position",
    "head_tilt": "head tilts down toward the shelf",
    "head_turn": "head turns toward a bin",
    "lifted_off": "object leaves the shelf",
    "slip": "object slips out of the hand",
    "falls": "object falls",
    "comes_to_rest": "object comes to rest",
    "contact": "arm touches something",
    "grasp_missed": "hand closes without holding the object",
    "timeout": "run stopped at its time limit",
    "external_push": "scheduled push on the wrist",
    "arm": "robot arm",
    "head": "robot head",
    "object": "graspable object",
    "bin": "bin",
    "furniture": "shelf",
    "position_x": "position along the shelf's depth (away from the robot)",
    "position_y": "position across the shelf (left is positive)",
    "position_z": "height above the floor",
}


class H2SimAdapter:
    name = "h2sim"
    domain = "humanoid_simulation"

    def map(self, bundle: LoadedBundle, edits: MappingEdits) -> TraceDataset:
        # Every Gate 1 edit this source can need is representable on the trace,
        # so the core applies them after mapping; nothing to consult here.
        findings: list[Finding] = []
        tables = bundle.tables
        if RUNS_TABLE not in tables:
            raise ValueError(f"h2sim adapter needs a {RUNS_TABLE!r} table")
        scenes: dict[Any, tuple[int, dict]] = {}
        for i, row in enumerate(tables.get(SCENES_TABLE) or []):
            scenes.setdefault(row.get(JOIN_KEY), (i, row))
        variants = self._variants(tables.get(VARIANTS_TABLE), findings)

        sources: dict[str, Source] = {}
        episodes: list[Episode] = []
        seen: set[str] = set()
        for i, run in enumerate(tables[RUNS_TABLE]):
            rid = str(run.get(JOIN_KEY))
            if rid in seen:
                findings.append(_f(Severity.ERROR, "duplicate-run", f"run {rid!r} appears twice; the later one was not read", rid))
                continue
            seen.add(rid)
            data = dict(run)
            origins = [bundle.row_origin(RUNS_TABLE, i)]
            hit = scenes.get(run.get(JOIN_KEY))
            if hit is None:
                findings.append(_f(Severity.ERROR, "unknown-scene", f"no scenes row has {JOIN_KEY} = {rid!r}", rid))
            else:
                keys = [k for k in hit[1] if k != JOIN_KEY]
                for k in keys:
                    data.setdefault(k, hit[1][k])  # merged by top-level key, as a reading plan's join merges it
                origins.append(bundle.row_origin(SCENES_TABLE, hit[0], keys))
            sid = f"record:{rid}"
            sources[sid] = Source(id=sid, media_type="application/json", data=data, license=bundle.manifest.license, origins=origins)
            episodes.append(self._episode(rid, sid, data, findings))

        known = {e.id: e for e in episodes}
        for ep in episodes:
            if ep.id in variants:
                base, omitted = variants[ep.id]
                if base not in known:
                    findings.append(_f(Severity.ERROR, "bad-variant", f"the base run {base!r} of re-run {ep.id!r} was not read", ep.id))
                elif not any(e.id == omitted and e.scheduled for e in known[base].events):
                    findings.append(_f(Severity.ERROR, "bad-variant", f"{omitted!r} is not a scheduled event of run {base!r}", ep.id))
                else:
                    ep.variant_of = VariantLink(of_episode_id=base, omitted_intervention_id=omitted)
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
            alt, base, omitted = row.get("alternative"), row.get("of"), row.get("omitted")
            if alt is None or base is None or omitted is None:
                findings.append(_f(Severity.WARNING, "bad-variant-row", f"variants row {i} lacks an alternative, base or omitted id"))
            else:
                out[str(alt)] = (str(base), str(omitted))
        return out

    def _episode(self, rid: str, sid: str, data: dict[str, Any], findings: list[Finding]) -> Episode:
        def ptr(path: str) -> list[Pointer]:
            return [Pointer(source_id=sid, kind="json_pointer", path=path)]

        entities: dict[str, Entity] = {}
        steps: dict[str, Step] = {}
        observations: list[Observation] = []
        events: list[Event] = []
        for j, row in enumerate(data.get("log") or []):
            for id_field, kind_field in (("actor", "actor_kind"), ("object", "object_kind"), ("entity", "entity_kind")):
                if row.get(id_field) is not None:
                    entities.setdefault(row[id_field], Entity(id=row[id_field], kind=row.get(kind_field)))
            for step_field, time_field in (("step", "time"), ("end_step", "end_time")):
                if row.get(step_field) is not None:
                    steps.setdefault(row[step_field], Step(id=row[step_field], index=-1, timestamp=_ts(row.get(time_field))))
            if all(row.get(k) is not None for k in ("entity", "quantity", "value")):
                observations.append(Observation(
                    id=f"/log/{j}", entity_id=row["entity"], quantity=row["quantity"], value=row["value"], unit=row.get("unit"),
                    step_id=row.get("step"), evidence=ptr(f"/log/{j}/value"),
                ))
            for id_field, type_field, role, scheduled in EVENT_FIELDS:
                if row.get(id_field) is None or row.get(type_field) is None:
                    continue
                who = (row.get("actor"), row.get("object")) if not scheduled else (row.get("actor"),)
                events.append(Event(
                    id=str(row[id_field]), type=str(row[type_field]), role=role, entity_ids=sorted({x for x in who if x is not None}),
                    step_id=row.get("step"), end_step_id=row.get("end_step"), scheduled=scheduled, evidence=ptr(f"/log/{j}"),
                ))
                if row[type_field] == "timeout":
                    findings.append(_f(Severity.WARNING, "run-timeout", "the run stopped at its time limit before every arm finished", rid))
        ordered = sorted(steps.values(), key=lambda s: s.timestamp)
        ordered = [s.model_copy(update={"index": i}) for i, s in enumerate(ordered)]
        outcomes = [
            Outcome(id=name, name=name, value=data[name], evidence=ptr(f"/{name}"))
            for name in OUTCOME_FIELDS if data.get(name) is not None
        ]
        return Episode(
            id=rid,
            time_model=TimeModel.TIMESTAMPED,
            split=None if data.get("split") is None else str(data["split"]),
            source_ids=[sid],
            entities=list(entities.values()),
            steps=ordered,
            observations=observations,
            events=events,
            outcomes=outcomes,
            metadata={"context": {k: str(data[k]) for k in CONTEXT_FIELDS if data.get(k)}},
        )


def _ts(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")) if value else None
    except ValueError:
        return None


def _f(severity: Severity, code: str, message: str, episode_id: str | None = None) -> Finding:
    return Finding(severity=severity, code=code, message=message, episode_id=episode_id)
