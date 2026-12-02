"""SimPhysQA adapter (source record schema 1.0.0, github.com/chirix33/simphysqa).

Records come either as one table ``records`` of complete source records
({schema_version, sample_id, input, reference, metadata}), or in the release's
split layout: tables ``inputs`` (public), ``references`` (private) and
``evaluator`` (metadata), joined on sample_id. An optional table ``pairs``
(alternative_sample_id, parent_sample_id, omitted_event_id) declares matched
omission runs.

The release asks several questions about one rollout: records sharing a
base_scenario_id carry the same trajectory and differ only in question and
answer_spec. They become ONE episode. A declared alternative shares its
parent's group id but is a different rollout, so it stays its own episode.

Mapping:
  trajectory group                -> Episode (time model CONTINUOUS, seconds)
  input.states + reference.states -> Steps; the last input state becomes the
                                     declared cutoff (nothing is hidden here)
  measurements, entity properties -> Observations bound by JSON pointer
  controller.controls             -> Events (role CONTROL)
  input.known_events              -> Events, scheduled (INTERVENTION if typed so);
                                     a recognised controller law restates the event
                                     and adds derived phase events (simphysqa_laws)
  reference.events                -> Events, realised
  pairs row                       -> Episode.variant_of

The source's own question, answer_spec and labels are QA content, not trace
content; they are kept only as metadata.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import TYPE_CHECKING, Any

from traceforge.adapters.simphysqa_laws import apply_laws
from traceforge.trace.model import (
    Entity,
    Episode,
    Event,
    EventRole,
    FileOrigin,
    Finding,
    Observation,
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

RECORDS_TABLE = "records"
INPUTS_TABLE = "inputs"
REFERENCES_TABLE = "references"
EVALUATOR_TABLE = "evaluator"
PAIRS_TABLE = "pairs"
SUPPORTED_SCHEMA = "1.0.0"
INTERVENTION_TYPES = {"scheduled_intervention"}
# The one series SimPhysQA's own annotation stage describes per domain (simphysqa/annotation.py).
FOCAL = {
    "robotic_arm": ("joint_1", "angle"),
    "driving": ("car", "forward_velocity"),
    "object_pushing_stacking": ("block_2", "position"),
    "tethered_load": ("load", "swing_angle"),
}


class SimPhysQAAdapter:
    name = "simphysqa"
    domain = "physics_simulation"

    def map(self, bundle: LoadedBundle, edits: MappingEdits) -> TraceDataset:
        # Every Gate 1 edit this source can need is representable on the trace,
        # so the core applies them after mapping; nothing to consult here.
        findings: list[Finding] = []
        records = self._records(bundle, findings)
        pairs = self._pairs(bundle.tables.get(PAIRS_TABLE), records, findings)
        sources: dict[str, Source] = {}
        vocabulary: dict[str, str] = {}
        episodes: list[Episode] = []

        origins = _record_origins(bundle)
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records.values():
            sid = record["sample_id"]
            if record.get("schema_version") != SUPPORTED_SCHEMA:
                findings.append(
                    _f(
                        Severity.WARNING,
                        "schema-version",
                        f"record schema {record.get('schema_version')!r}; adapter written for {SUPPORTED_SCHEMA}",
                        sid,
                    )
                )
            sources[f"record:{sid}"] = Source(
                id=f"record:{sid}",
                media_type="application/json",
                data=record,
                license=bundle.manifest.license,
                origins=origins.get(sid, []),
            )
            if sid not in pairs:
                groups[record["metadata"].get("base_scenario_id") or sid].append(record)

        episode_of_sample: dict[str, str] = {}
        for group_id, members in groups.items():
            # Each record's reference is cut at its own question's horizon, so the
            # record reaching furthest holds the whole rollout seen in this group.
            base = max(members, key=lambda r: len(r["reference"].get("states", [])))
            same = [base]  # first: every pointer in the episode refers into it
            for other in members:
                if other is base:
                    continue
                if _same_rollout(base, other):
                    same.append(other)
                else:
                    findings.append(
                        _f(
                            Severity.ERROR,
                            "group-trajectory-mismatch",
                            f"{other['sample_id']!r} shares scenario group {group_id!r} with "
                            f"{base['sample_id']!r} but is not a prefix of the same rollout; if it is "
                            "a matched alternative, declare it in the pairs table",
                            group_id,
                        )
                    )
            episodes.append(self._episode(base, group_id, same, vocabulary, findings))
            episode_of_sample.update((r["sample_id"], group_id) for r in same)

        for sid, (parent, omitted) in pairs.items():
            ep = self._episode(records[sid], sid, [records[sid]], vocabulary, findings)
            if parent not in episode_of_sample:
                findings.append(_f(Severity.ERROR, "bad-pair", f"parent record {parent!r} not found", sid))
            else:
                # The validator checks that the omitted event is an intervention of the parent.
                ep.variant_of = VariantLink(of_episode_id=episode_of_sample[parent], omitted_intervention_id=omitted)
            episodes.append(ep)

        return TraceDataset(
            dataset_id=bundle.manifest.dataset_id,
            domain=self.domain,
            adapter=self.name,
            vocabulary=vocabulary,
            sources=sources,
            episodes=episodes,
            findings=findings,
        )

    def _records(self, bundle: LoadedBundle, findings: list[Finding]) -> dict[str, dict[str, Any]]:
        tables = bundle.tables
        if RECORDS_TABLE in tables:
            rows = tables[RECORDS_TABLE]
        elif INPUTS_TABLE in tables:
            rows = _join_split_tables(tables, findings)
        else:
            raise ValueError(
                f"simphysqa adapter needs a {RECORDS_TABLE!r} table or the split "
                f"{INPUTS_TABLE!r}/{REFERENCES_TABLE!r}/{EVALUATOR_TABLE!r} tables"
            )
        records: dict[str, dict[str, Any]] = {}
        for i, record in enumerate(rows):
            sid = record.get("sample_id")
            missing = [k for k in ("sample_id", "input", "reference", "metadata") if k not in record]
            if missing:
                findings.append(_f(Severity.ERROR, "incomplete-record", f"row {i} lacks {missing}; skipped", sid))
            elif sid in records:
                findings.append(_f(Severity.ERROR, "duplicate-sample", f"sample {sid!r} appears twice; kept the first", sid))
            else:
                records[sid] = record
        return records

    def _pairs(
        self, rows: list[dict[str, Any]] | None, records: dict[str, dict[str, Any]], findings: list[Finding]
    ) -> dict[str, tuple[str, str]]:
        pairs: dict[str, tuple[str, str]] = {}
        for i, row in enumerate(rows or []):
            alt, parent, omitted = row.get("alternative_sample_id"), row.get("parent_sample_id"), row.get("omitted_event_id")
            if not (alt and parent and omitted):
                findings.append(_f(Severity.ERROR, "bad-pair", f"pairs row {i} needs alternative/parent/omitted ids"))
            elif alt not in records:
                findings.append(_f(Severity.ERROR, "bad-pair", f"pairs row {i}: no record {alt!r}"))
            else:
                pairs[str(alt)] = (str(parent), str(omitted))
        return pairs

    def _episode(
        self,
        record: dict[str, Any],
        episode_id: str,
        members: list[dict[str, Any]],
        vocabulary: dict[str, str],
        findings: list[Finding],
    ) -> Episode:
        """Build the episode from ``record``; ``members`` share its trajectory."""
        sid = episode_id
        source_id = f"record:{record['sample_id']}"
        inp, ref, meta = record["input"], record["reference"], record["metadata"]

        def ptr(path: str) -> Pointer:
            return Pointer(source_id=source_id, kind="json_pointer", path=path)

        if meta.get("record_origin") != "simulation":
            findings.append(
                _f(
                    Severity.WARNING,
                    "not-simulated",
                    f"record_origin is {meta.get('record_origin')!r}; values were not simulated "
                    "and must not be used for training or evaluation",
                    sid,
                )
            )
        status = meta.get("validation", {}).get("status")
        if status != "accepted":
            findings.append(_f(Severity.WARNING, "not-accepted", f"source validation status is {status!r}", sid))

        entities: list[Entity] = []
        observations: list[Observation] = []
        for ei, ent in enumerate(inp.get("entities", [])):
            entities.append(Entity(id=ent["entity_id"], kind=ent["type"]))
            vocabulary.setdefault(ent["type"], ent["type"].replace("_", " "))
            for pi, prop in enumerate(ent.get("properties", [])):
                observations.append(
                    Observation(
                        id=f"property/{ent['entity_id']}/{prop['name']}/{pi}",
                        entity_id=prop.get("entity_id", ent["entity_id"]),
                        quantity=prop["name"],
                        value=prop["value"],
                        unit=prop.get("unit"),
                        frame=prop.get("frame"),
                        evidence=[ptr(f"/input/entities/{ei}/properties/{pi}/value")],
                    )
                )

        steps: dict[str, Step] = {}
        for part in ("input", "reference"):
            for si, state in enumerate(record[part].get("states", [])):
                st_id = state["state_id"]
                if st_id in steps:
                    findings.append(_f(Severity.ERROR, "duplicate-state", f"state {st_id!r} appears twice", sid))
                    continue
                steps[st_id] = Step(id=st_id, index=state["step_index"], t=state["timestamp"])
                for mi, m in enumerate(state.get("measurements", [])):
                    observations.append(
                        Observation(
                            id=f"{st_id}/{m['entity_id']}/{m['name']}/{mi}",
                            entity_id=m["entity_id"],
                            quantity=m["name"],
                            value=m["value"],
                            unit=m.get("unit"),
                            frame=m.get("frame"),
                            step_id=st_id,
                            evidence=[ptr(f"/{part}/states/{si}/measurements/{mi}/value")],
                        )
                    )
                for ri, rel in enumerate(state.get("relations", [])):
                    # Spatial/contact predicates at one step, e.g. block_1 on block_2.
                    observations.append(
                        Observation(
                            id=f"{st_id}/{rel['subject_id']}/{rel['predicate']}/r{ri}",
                            entity_id=rel["subject_id"],
                            quantity=rel["predicate"],
                            value=rel["object_id"],
                            step_id=st_id,
                            evidence=[ptr(f"/{part}/states/{si}/relations/{ri}/object_id")],
                        )
                    )

        events: list[Event] = []
        controller = inp.get("controller", {})
        for ci, c in enumerate(controller.get("controls", [])):
            events.append(
                Event(
                    id=f"control/{c['entity_id']}/{c['channel']}/{ci}",
                    type=c["channel"],
                    role=EventRole.CONTROL,
                    entity_ids=[c["entity_id"]],
                    t_start=c["start_time"],
                    t_end=c["end_time"],
                    parameters=[
                        Quantity(name=c["channel"], value=c["value"], unit=c.get("unit"), frame=c.get("frame"), entity_id=c["entity_id"])
                    ],
                    scheduled=True,
                    evidence=[ptr(f"/input/controller/controls/{ci}")],
                )
            )
        for part, key, scheduled in (("input", "known_events", True), ("reference", "events", False)):
            for ki, ev in enumerate(record[part].get(key, [])):
                role = EventRole.INTERVENTION if ev["type"] in INTERVENTION_TYPES else EventRole.OCCURRENCE
                params = [
                    Quantity(name=p["name"], value=p["value"], unit=p.get("unit"), frame=p.get("frame"), entity_id=p.get("entity_id"))
                    for p in ev.get("parameters", [])
                ]
                vocabulary.setdefault(ev["type"], ev["type"].replace("_", " "))
                events.append(
                    Event(
                        id=ev["event_id"] if scheduled else f"realised/{ev['event_id']}",
                        type=ev["type"],
                        label=ev.get("description"),
                        role=role,
                        entity_ids=sorted({p.entity_id for p in params if p.entity_id}),
                        t_start=ev["start_time"],
                        t_end=ev["end_time"],
                        parameters=params,
                        scheduled=scheduled,
                        evidence=[ptr(f"/{part}/{key}/{ki}")],
                    )
                )

        events, law_findings = apply_laws(inp, events, ptr, vocabulary, sid)
        findings.extend(law_findings)

        observed = inp.get("states", [])
        cutoff = observed[-1]["state_id"] if observed else None
        if observed and observed[-1]["timestamp"] != inp.get("observation_cutoff"):
            findings.append(
                _f(
                    Severity.WARNING,
                    "cutoff-mismatch",
                    f"last observed state is at {observed[-1]['timestamp']} s but observation_cutoff is "
                    f"{inp.get('observation_cutoff')} s",
                    sid,
                )
            )
        return Episode(
            id=sid,
            time_model=TimeModel.CONTINUOUS,
            time_unit="s",
            split=meta.get("split"),
            source_ids=[f"record:{m['sample_id']}" for m in members],
            entities=entities,
            steps=sorted(steps.values(), key=lambda s: s.index),
            observations=observations,
            events=events,
            declared_cutoff_step_id=cutoff,
            metadata={
                "subdomain": inp.get("domain"),
                "base_scenario_id": meta.get("base_scenario_id"),
                "split_group_id": meta.get("split_group_id"),
                "distribution": meta.get("distribution"),
                "controller_mode": controller.get("mode"),
                # Read by the description stage (both keys are part of the episode contract):
                # public setting text, and the series SimPhysQA describes per domain.
                "context": {
                    k: v
                    for k, v in {
                        "setting": inp.get("global_context"),
                        "coordinate_convention": inp.get("coordinate_convention"),
                        "controller": controller.get("description"),
                    }.items()
                    if v
                },
                "description_focus": [{"entity": e, "quantity": q} for e, q in [FOCAL[inp["domain"]]]]
                if inp.get("domain") in FOCAL
                else [],
                # Read by the item builders: the source's public scoring tolerances.
                "answer_tolerances": _tolerances(members),
                "source_tasks": [
                    {
                        "sample_id": m["sample_id"],
                        "task_type": m["input"].get("task_type"),
                        "question": m["input"].get("question"),
                        "target_ids": [t["target_id"] for t in m["input"].get("answer_spec", [])],
                    }
                    for m in members
                ],
            },
        )


_TASK_FIELDS = {"question", "answer_spec", "task_type"}

# The source's comparison rule: quaternion orientations by sign-invariant rotation angle,
# other vectors by Euclidean norm, scalars by absolute difference, flags exactly.
_METRICS = {"vector": "euclidean", "boolean": "exact", "number": "absolute", "integer": "absolute"}


def _tolerances(members: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One tolerance per answered (entity, quantity), from the members' public answer_spec."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for m in members:
        for t in m["input"].get("answer_spec", []):
            key = (t["entity_id"], t["quantity"])
            if key in out or t.get("answer_type") not in _METRICS:
                continue
            metric = "rotation_angle" if t["quantity"] == "orientation" and t["answer_type"] == "vector" else _METRICS[t["answer_type"]]
            out[key] = {
                "entity": t["entity_id"],
                "quantity": t["quantity"],
                "unit": t.get("unit"),
                "frame": t.get("frame"),
                "metric": metric,
                "absolute": float(t.get("absolute_tolerance", 0.0)),
                "relative": float(t.get("relative_tolerance", 0.0)),
            }
    return [out[k] for k in sorted(out)]


def _canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


def _same_rollout(base: dict[str, Any], other: dict[str, Any]) -> bool:
    """True if ``other`` describes the same rollout as ``base``, possibly to a shorter
    horizon: identical public input apart from the question, and every future
    state and realised event it has appears unchanged in ``base``."""

    def public(record: dict[str, Any]) -> str:
        return _canon({k: v for k, v in record["input"].items() if k not in _TASK_FIELDS})

    if public(base) != public(other) or base["metadata"].get("split") != other["metadata"].get("split"):
        return False
    for key, id_field in (("states", "state_id"), ("events", "event_id")):
        known = {item[id_field]: _canon(item) for item in base["reference"].get(key, [])}
        if any(known.get(item[id_field]) != _canon(item) for item in other["reference"].get(key, [])):
            return False
    return True


def _join_split_tables(tables: dict[str, list[dict[str, Any]]], findings: list[Finding]) -> list[dict[str, Any]]:
    """Rebuild full records from the release's inputs / references / evaluator files.
    The three parts use disjoint top-level keys, so JSON pointer paths are unchanged."""
    parts = {}
    for name, key in ((REFERENCES_TABLE, "reference"), (EVALUATOR_TABLE, "metadata")):
        if name not in tables:
            raise ValueError(f"split layout needs a {name!r} table alongside {INPUTS_TABLE!r}")
        parts[key] = {row.get("sample_id"): row.get(key) for row in tables[name]}
    rows = []
    for row in tables[INPUTS_TABLE]:
        sid = row.get("sample_id")
        record = dict(row)
        for key, by_id in parts.items():
            if sid in by_id:
                record[key] = by_id[sid]
            else:
                findings.append(_f(Severity.ERROR, f"missing-{key}", f"no {key} row for sample {sid!r}", sid))
        rows.append(record)
    known = {r.get("sample_id") for r in tables[INPUTS_TABLE]}
    for key, by_id in parts.items():
        orphans = sorted(set(by_id) - known)
        if orphans:
            findings.append(
                _f(Severity.WARNING, "orphan-rows", f"{len(orphans)} {key} rows have no public input, e.g. {orphans[0]!r}")
            )
    return rows


def _record_origins(bundle: LoadedBundle) -> dict[str, list[FileOrigin]]:
    """The file and row each record came from: one row of the records table, or (the split
    layout, which ``_join_split_tables`` merges by top-level key) one row of each part."""
    out: dict[str, dict[str, FileOrigin]] = defaultdict(dict)
    for table, keys in ((RECORDS_TABLE, []), (INPUTS_TABLE, []), (REFERENCES_TABLE, ["reference"]), (EVALUATOR_TABLE, ["metadata"])):
        for i, row in enumerate(bundle.tables.get(table) or []):
            out[row.get("sample_id")].setdefault(table, bundle.row_origin(table, i, keys))  # a repeat keeps the first
    return {sid: list(parts.values()) for sid, parts in out.items()}


def _f(severity: Severity, code: str, message: str, episode_id: str | None = None) -> Finding:
    return Finding(severity=severity, code=code, message=message, episode_id=episode_id)
