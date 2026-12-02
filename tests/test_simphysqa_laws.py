import copy

import pytest

from test_simphysqa_adapter import DRIVING, make_bundle
from traceforge.adapters.simphysqa_laws import LAWS
from traceforge.freeze.models import PublicView
from traceforge.ingest import ingest
from traceforge.language import build_language
from traceforge.trace.model import EventRole, Provenance, Severity

EVENT_ID = DRIVING["input"]["known_events"][0]["event_id"]


def with_law(kind, entity, unit, magnitude, start, end, parameters=(), controls=(), equation=None):
    """The real driving record, re-declared under another of SimPhysQA's controller laws."""
    record = copy.deepcopy(DRIVING)
    inp = record["input"]
    if entity not in {e["entity_id"] for e in inp["entities"]}:
        inp["entities"].append({"entity_id": entity, "type": entity, "properties": []})
    inp["controller"]["equations"] = [equation or LAWS[kind]]
    inp["controller"]["parameters"] = [{"frame": "world", **p} for p in parameters]
    inp["controller"]["controls"] = list(controls)
    (event,) = inp["known_events"]
    event.update(start_time=start, end_time=end)
    event["parameters"] = [{"entity_id": entity, "frame": "world", "name": "magnitude", "unit": unit, "value": magnitude}]
    record["reference"]["events"] = []
    return record


def tether(**changes):
    args = dict(kind="support_acceleration_phases", entity="support", unit="m/s^2", magnitude=0.37, start=0.534, end=0.734,
                parameters=[{"entity_id": "support", "name": "acceleration", "unit": "m/s^2", "value": 0.37}])
    return with_law(**{**args, **changes})


def arm(magnitude=0.5, control_frame="joint_local"):
    control = {"channel": "applied_torque", "entity_id": "joint_1", "frame": control_frame, "interpolation": "constant",
               "start_time": 0.0, "end_time": 2.0, "unit": "N*m", "value": 0.3}
    return with_law("additive_joint_torque", "joint_1", "N*m", magnitude, 0.4619, 0.5619, controls=[control])


def push(start=0.6, end=0.7, force=1.07):
    return with_law("force_at_center_of_mass", "block_1", "N", 1.07, start, end,
                    parameters=[{"entity_id": "block_1", "name": "force", "unit": "N", "value": force}])


def mapped(tmp_path, record):
    tmp_path.mkdir(parents=True, exist_ok=True)
    result = ingest(make_bundle(tmp_path / "b", [record]))
    (ep,) = result.dataset.episodes
    return result, ep, {e.id: e for e in ep.events}


def test_real_brake_law_restates_the_event_with_its_evidence(tmp_path):
    result, ep, events = mapped(tmp_path, DRIVING)
    assert result.ok and not [f for f in result.findings if f.severity is not Severity.INFO]
    brake = events[EVENT_ID]
    assert brake.label.startswith("The controller equation declares zero-velocity braking on each axle")
    assert "this is a limit, not the braking torque actually applied" in brake.label
    assert [p.path for p in brake.evidence] == ["/input/known_events/0", "/input/controller/equations/0", "/input/controller/parameters/1"]


def test_tether_phases_are_derived_events_with_exact_bounds(tmp_path):
    result, ep, events = mapped(tmp_path, tether())
    assert result.ok
    first, second = events[f"{EVENT_ID}/phase-1"], events[f"{EVENT_ID}/phase-2"]
    assert (first.t_start, first.t_end, second.t_start, second.t_end) == (0.534, 0.634, 0.634, 0.734)  # 0.534 + 0.1, exactly
    assert [first.parameters[0].value, second.parameters[0].value] == [0.37, -0.37]
    assert {first.role, second.role} == {EventRole.CONTROL} and first.scheduled and second.scheduled
    assert first.provenance is Provenance.DERIVED and len(first.evidence) == 3
    assert result.dataset.vocabulary["positive_acceleration_phase"] == "positive acceleration phase"
    assert "then -0.37 m/s^2 until its end" in events[EVENT_ID].label

    lang = build_language(PublicView(episode=ep, texts={}), result.dataset.vocabulary)
    by_time = {s.t: s.id for s in ep.steps}

    def claims_at(t):
        return [c.text for u in lang.units if u.unit_id == by_time[t] for c in u.claims]

    assert any("positive acceleration phase becomes scheduled active on support" in c for c in claims_at(0.54))
    at_064 = claims_at(0.64)  # the phase boundary (0.634 s) falls between this step and the one before
    assert any("interval of declared control input positive acceleration phase has ended" in c for c in at_064)
    assert any("negative acceleration phase becomes scheduled active on support" in c for c in at_064)
    assert any("positive acceleration phase is scheduled to end at 0.634 s" in c for c in at_064)
    assert any("It is derived from the source's declarations" in c.text for c in lang.summary)


def test_arm_pulse_is_an_increment_and_frames_stay_unresolved(tmp_path):
    _, _, events = mapped(tmp_path, arm())
    label = events[EVENT_ID].label
    assert "+0.5 N*m is added to joint_1's base torque" in label and "not the total or a verified applied torque" in label
    assert "how the two relate is not stated, so no total torque is inferred" in label
    assert "/input/controller/controls/0" in [p.path for p in events[EVENT_ID].evidence]
    _, _, same_frame = mapped(tmp_path / "x", arm(control_frame="world"))
    assert "not stated" not in same_frame[EVENT_ID].label


def test_push_names_direction_and_application_point(tmp_path):
    _, _, events = mapped(tmp_path, push())
    assert "+x force of 1.07 N (world frame) on block_1, applied at its instantaneous center of mass" in events[EVENT_ID].label


@pytest.mark.parametrize(
    "record, message",
    [
        (arm(magnitude=0.6), "contradicts the declared +0.5 N*m"),
        (push(end=0.8), "not the declared 0.1 s"),
        (push(force=2.0), "contradicts the event magnitude"),
        (tether(end=0.834), "not the declared two phases"),
        (tether(parameters=[]), "exactly one declared acceleration"),
        (with_law("brake_torque_limit", "car", "N*m", 0.3, 0.459, 2.0,
                  parameters=[{"entity_id": "car", "name": "brake_torque_limit", "unit": "N*m", "value": 0.3}]), "brake limit"),
    ],
)
def test_a_law_that_contradicts_its_event_blocks_gate_1(tmp_path, record, message):
    result, _, events = mapped(tmp_path, record)
    errors = [f for f in result.findings if f.code == "law-contradiction"]
    assert not result.ok and len(errors) == 1 and message in errors[0].message
    assert events[EVENT_ID].label.startswith("Known scheduled intervention")  # source text kept
    assert not any(e.provenance is Provenance.DERIVED for e in events.values())


def test_an_unknown_law_is_left_unresolved(tmp_path):
    record = tether(equation=LAWS["support_acceleration_phases"].replace("0.1s", "0.15s"))  # not the exact string
    result, _, events = mapped(tmp_path, record)
    assert result.ok and [f.code for f in result.findings if f.code.startswith("law-")] == ["law-unrecognized"]
    assert events[EVENT_ID].label.startswith("Known scheduled intervention") and len(events) == 1
