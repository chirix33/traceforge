"""The h2sim adapter (a simulated humanoid's robot log) and its hand-written reading plan.

A small bundle in the generator's format is built here by hand (no MuJoCo needed): a one-arm run with
a scheduled push that makes the cup slip, its re-run without the push (identical before it), a
two-arm run, and a run that misses its grasp and hits the time limit."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from traceforge.adapters import get_adapter
from traceforge.capability import Family, build_report
from traceforge.ingest import MappingEdits, load_bundle
from traceforge.ingest.plan import ReadingPlan
from traceforge.ingest.plan_reader import execute, unread_fields
from traceforge.ingest.plan_score import compare
from traceforge.trace import EventRole, Severity, TimeModel, validate_dataset
from traceforge.trace.timeline import step_positions

PLAN = Path(__file__).parent / "fixtures" / "plans" / "h2-sim-events.json"
T0 = datetime(2026, 11, 23, 9, 0, tzinfo=UTC)
KIND = {"right_arm": "arm", "left_arm": "arm", "head": "head", "robot": "robot", "shelf": "furniture",
        "right_bin": "bin", "left_bin": "bin", "cup": "object", "block": "object"}
PUSH_AT = 3.0


def _at(start, t):
    return (start + timedelta(milliseconds=round(t * 1000))).isoformat(timespec="milliseconds")


def _step(t):
    return f"t{round(t * 1000):05d}"


def _event(start, eid, typ, actor, obj, t0, t1=None, scheduled=False):
    row = {"time": _at(start, t0), "step": _step(t0), "row": "event", "actor": actor, "actor_kind": KIND[actor]}
    if obj:
        row |= {"object": obj, "object_kind": KIND[obj]}
    if t1 is not None and t1 > t0:
        row |= {"end_time": _at(start, t1), "end_step": _step(t1)}
    return row | ({"intervention": eid, "intervention_type": typ} if scheduled else {"event": eid, "type": typ})


def _readings(start, obj, path):
    """path: t -> (x, y, z), sampled every 0.5 s."""
    rows = []
    for k in range(11):
        t = k * 0.5
        for axis, v in zip("xyz", path(t)):
            rows.append({"time": _at(start, t), "step": _step(t), "row": "reading", "entity": obj, "entity_kind": "object",
                         "quantity": f"position_{axis}", "value": round(v, 4), "unit": "m"})
    return rows


def _cup(pushed):
    def path(t):
        if t < 1.6:
            return 0.3613, -0.0813, 1.2953
        if not pushed or t <= PUSH_AT:  # the reading at the push's own time is taken before it acts
            return 0.3613 - 0.01 * (t - 1.6), -0.0813 - 0.1 * (t - 1.6), 1.2953 + 0.05 * min(t - 1.6, 1.0)
        return 0.3417, -0.2227, 1.2949  # slipped and came to rest on the shelf
    return path


def _one_arm(run_id, pushed, start):
    s = start
    log = [
        _event(s, "head_tilt", "head_tilt", "head", "shelf", 0.0, 0.5),
        _event(s, "right_arm_reach", "reach", "right_arm", "cup", 0.0, 0.7),
        _event(s, "right_arm_descend", "descend", "right_arm", "cup", 0.7, 1.2),
        _event(s, "right_arm_hand_close", "hand_close", "right_arm", "cup", 1.2, 1.5),
        _event(s, "right_arm_lift", "lift", "right_arm", "cup", 1.5, 2.3),
        _event(s, "head_turn", "head_turn", "head", "right_bin", 1.5, 2.3),
        _event(s, "cup_lifted_off", "lifted_off", "cup", "shelf", 2.0),
        _event(s, "right_arm_transport", "transport", "right_arm", "cup", 2.3, 3.8),
    ]
    if pushed:
        log += [
            _event(s, "push", "external_push", "right_arm", None, PUSH_AT, PUSH_AT + 0.15, scheduled=True),
            _event(s, "right_arm_slip", "slip", "right_arm", "cup", 3.04),
            _event(s, "cup_falls", "falls", "cup", None, 3.04, 3.2),
            _event(s, "cup_comes_to_rest", "comes_to_rest", "cup", "shelf", 3.2),
        ]
    else:
        log += [
            _event(s, "right_arm_hand_open", "hand_open", "right_arm", "cup", 3.8, 4.0),
            _event(s, "cup_falls", "falls", "cup", None, 3.8, 3.9),
            _event(s, "cup_comes_to_rest", "comes_to_rest", "cup", "right_bin", 3.9),
        ]
    log += [_event(s, "right_arm_retreat", "retreat", "right_arm", None, 4.0, 4.8)]
    log += _readings(s, "cup", _cup(pushed))
    scene = {"run_id": run_id, "scenario": "scene-1", "split": "train", "seed": 7, "task": "one_arm", "grip": "weak",
             "push_arm": "right" if pushed else None, "push_at_s": PUSH_AT if pushed else None,
             "objects": "cup cylinder 0.15 kg at (0.36, -0.08)", "right_object": "cup", "right_bin": "right_bin",
             "right_delay_s": 0.0, "left_object": None, "left_bin": None, "left_delay_s": None,
             "objects_in_target_bin": 0 if pushed else 1, "result": "fail" if pushed else "success", "duration_s": 5.0}
    return log, scene


def _two_arms(start):
    s = start
    log = []
    for side, obj, bin_, d in (("right", "cup", "right_bin", 0.0), ("left", "block", "left_bin", 0.4)):
        log += [
            _event(s, f"{side}_arm_reach", "reach", f"{side}_arm", obj, d, d + 0.7),
            _event(s, f"{side}_arm_hand_close", "hand_close", f"{side}_arm", obj, d + 0.7, d + 1.0),
            _event(s, f"{side}_arm_lift", "lift", f"{side}_arm", obj, d + 1.0, d + 1.8),
            _event(s, f"{side}_arm_transport", "transport", f"{side}_arm", obj, d + 1.8, d + 3.0),
            _event(s, f"{side}_arm_hand_open", "hand_open", f"{side}_arm", obj, d + 3.0, d + 3.2),
            _event(s, f"{obj}_comes_to_rest", "comes_to_rest", obj, bin_, d + 3.3),
        ]
        sign = -1 if side == "right" else 1
        log += _readings(s, obj, lambda t, sign=sign, d=d: (0.3712 - 0.012 * max(0.0, t - d), sign * (0.0517 + 0.06 * max(0.0, t - d)),
                                                            1.2753 + 0.021 * min(max(0.0, t - d - 1.0), 1.0)))
    scene = {"run_id": "run-2", "scenario": "scene-2", "split": "test", "seed": 8, "task": "both_arms", "grip": "firm",
             "push_arm": None, "push_at_s": None, "objects": "cup ...; block ...", "right_object": "cup", "right_bin": "right_bin",
             "right_delay_s": 0.0, "left_object": "block", "left_bin": "left_bin", "left_delay_s": 0.4,
             "objects_in_target_bin": 2, "result": "success", "duration_s": 4.0}
    return log, scene


def _missed(start):
    s = start
    log = [
        _event(s, "right_arm_reach", "reach", "right_arm", "cup", 0.0, 0.7),
        _event(s, "right_arm_hand_close", "hand_close", "right_arm", "cup", 0.7, 1.0),
        _event(s, "right_arm_grasp_missed", "grasp_missed", "right_arm", "cup", 1.0),
        _event(s, "robot_timeout", "timeout", "robot", None, 5.0),
    ] + _readings(s, "cup", lambda t: (0.3388, -0.1012, 1.2953))
    scene = {"run_id": "run-3", "scenario": "scene-3", "split": "train", "seed": 9, "task": "one_arm", "grip": "firm",
             "push_arm": None, "push_at_s": None, "objects": "cup ...", "right_object": "cup", "right_bin": "right_bin",
             "right_delay_s": 0.0, "left_object": None, "left_bin": None, "left_delay_s": None,
             "objects_in_target_bin": 0, "result": "fail", "duration_s": 5.0}
    return log, scene


def make_bundle(root: Path, variants=None) -> Path:
    root.mkdir()
    built = [("run-1", *_one_arm("run-1", True, T0), T0),
             ("run-1-nopush", *_one_arm("run-1-nopush", False, T0 + timedelta(hours=8)), T0 + timedelta(hours=8)),
             ("run-2", *_two_arms(T0 + timedelta(minutes=2)), T0 + timedelta(minutes=2)),
             ("run-3", *_missed(T0 + timedelta(minutes=4)), T0 + timedelta(minutes=4))]
    runs = [{"run_id": rid, "scenario": scene["scenario"], "started_at": start.isoformat(),
             "log": sorted(log, key=lambda r: (r["time"], r["row"], r.get("event") or r.get("intervention") or r.get("entity"), r.get("quantity", "")))}
            for rid, log, scene, start in built]
    tables = {"runs": runs, "scenes": [scene for _, _, scene, _ in built],
              "variants": variants if variants is not None else [{"alternative": "run-1-nopush", "of": "run-1", "omitted": "push"}]}
    for name, rows in tables.items():
        (root / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"manifest_version": "1", "dataset_id": "h2", "domain": "humanoid_simulation", "adapter": "h2sim",
                "tables": [{"id": t, "path": f"{t}.jsonl"} for t in tables]}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _gold(tmp_path, **kw):
    b = load_bundle(make_bundle(tmp_path / "h2", **kw))
    return b, get_adapter("h2sim").map(b, MappingEdits())


def test_maps_runs_to_timestamped_episodes(tmp_path):
    _, ds = _gold(tmp_path)
    assert [f for f in validate_dataset(ds) if f.severity is Severity.ERROR] == []
    base, alt, two, missed = ds.episodes
    assert [e.id for e in ds.episodes] == ["run-1", "run-1-nopush", "run-2", "run-3"]
    assert base.time_model is TimeModel.TIMESTAMPED and base.time_unit is None and base.declared_cutoff_step_id is None
    assert [s.index for s in base.steps] == list(range(len(base.steps)))
    pos = step_positions(base)
    assert pos["t00000"] == 0.0 and pos["t03000"] == 3.0  # seconds since the run's first timestamp, whatever the date
    assert step_positions(alt)["t03000"] == 3.0  # the re-run starts 8 hours later and reads the same
    push = next(e for e in base.events if e.id == "push")
    assert (push.role, push.scheduled, push.entity_ids, push.end_step_id) == (EventRole.INTERVENTION, True, ["right_arm"], "t03150")
    assert all(e.role is EventRole.OCCURRENCE and not e.scheduled for e in base.events if e.id != "push")
    reach = next(e for e in base.events if e.type == "reach")
    assert reach.entity_ids == ["cup", "right_arm"] and reach.evidence[0].path.startswith("/log/")
    assert next(e for e in base.events if e.type == "lifted_off").end_step_id is None  # a point event
    kinds = {x.id: x.kind for x in two.entities}
    assert kinds == {"right_arm": "arm", "left_arm": "arm", "cup": "object", "block": "object", "right_bin": "bin", "left_bin": "bin"}
    assert {o.quantity for o in base.observations} == {"position_x", "position_y", "position_z"}
    assert {(o.name, o.value) for o in base.outcomes} == {("objects_in_target_bin", 0), ("result", "fail")}
    assert all(o.step_id is None for o in base.outcomes)
    assert (alt.variant_of.of_episode_id, alt.variant_of.omitted_intervention_id) == ("run-1", "push")
    assert base.metadata == {"context": {"task": "one_arm", "grip": "weak", "objects": "cup cylinder 0.15 kg at (0.36, -0.08)"}}
    # the joined scene row is part of the cited record, so outcome pointers resolve against it
    assert ds.sources["record:run-1"].data["objects_in_target_bin"] == 0
    assert [(f.code, f.episode_id) for f in ds.findings] == [("run-timeout", "run-3")]
    assert "external_push" in ds.vocabulary and "position_x" in ds.vocabulary


def test_a_variant_must_leave_out_a_scheduled_event(tmp_path):
    _, ds = _gold(tmp_path, variants=[{"alternative": "run-1-nopush", "of": "run-1", "omitted": "right_arm_slip"}])
    assert next(e for e in ds.episodes if e.id == "run-1-nopush").variant_of is None
    assert [(f.severity, f.code) for f in ds.findings if f.code == "bad-variant"] == [(Severity.ERROR, "bad-variant")]


def test_all_five_families_supported(tmp_path):
    _, ds = _gold(tmp_path)
    report = build_report(ds)
    assert {f.family.value: f.status.value for f in report.families} == {f.value: "supported" for f in Family}
    assert report.reserved_alternatives == 1
    cf = next(f for f in report.families if f.family is Family.COUNTERFACTUAL)
    assert next(r for r in cf.requirements if r.id == "prefix-matches").passed == 1


def test_questions_ask_what_begins_next_and_which_object(tmp_path):
    from test_items import build, of

    from traceforge.items import ItemOptions

    _, ds = _gold(tmp_path)
    items, _ = build(ds, options=ItemOptions(max_per_episode=10))
    nxt = of(items, Family.PREDICTIVE, "next-events-timed")
    assert nxt and all(i.public.question.startswith("The record is observed up to ") for i in nxt)
    which = [i for i in of(items, Family.CLARIFICATION, "withheld-entity") if i.episode_id == "run-2"]
    assert which and set(which[0].private.withheld.options) == {"block", "cup"}
    (cf,) = of(items, Family.COUNTERFACTUAL)
    assert cf.private.derivation["omitted_intervention_id"] == "push"


def test_hand_plan_reproduces_the_adapter(tmp_path):
    b, gold = _gold(tmp_path)
    plan = ReadingPlan.model_validate_json(PLAN.read_text(encoding="utf-8"))
    assert unread_fields(b, plan) == []
    s = compare(gold, execute(b, plan))
    assert s["episodes"]["gold"] == s["episodes"]["pred"] == s["episodes"]["aligned"] == 4
    assert set(s["episode_fields"].values()) == {"4/4"}
    for kind in ("steps", "observations", "events_core", "events_full", "outcomes", "entities"):
        assert s["facts"][kind]["precision"] == s["facts"][kind]["recall"] == 1.0, kind
    num, den = s["observation_pointers_same"].split("/")
    assert num == den and int(den) > 0
    assert s["errors"] == 0 and s["verdicts_match"] == s["families"] == 5
