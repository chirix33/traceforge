"""SimPhysQA's declared controller laws, kept as adapter knowledge.

Ported from simphysqa/events.py (``LAWS``, ``controller_profile``) and
event_descriptions.py. SimPhysQA recognises four controllers by their exact
public equation strings and guesses nothing else: equations are never
executed, and an unrecognised law keeps the source's generic event text.

A recognised law becomes ordinary trace content, so the core can restate it
without knowing any physics:

* the scheduled intervention's label becomes the law's statement: what is an
  increment versus a total, a limit versus a realised value, direction and
  application point. Its evidence gains pointers to the equation and the
  controller entries the statement rests on;
* the tethered-load law's two acceleration phases become two derived control
  events, so the event language reports each phase's interval exactly.

A recognised law that contradicts its event (magnitude, frame, duration) is
an error, as in SimPhysQA.
"""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from typing import Any

from traceforge.trace.display import number
from traceforge.trace.model import Event, EventRole, Finding, Pointer, Provenance, Quantity, Severity

LAWS_VERSION = "simphysqa-event-links/1.0.0"  # the SimPhysQA rule version these strings come from
# Declared laws, verbatim from the source's controller equations. Never evaluated.
LAWS = {
    "additive_joint_torque": "tau_1=tau_2=joint_torque_Nm; add +0.5 N*m to joint_1 during the scheduled pulse; viscous damping=0.05 N*m*s/rad.",
    "brake_torque_limit": "After onset, each axle uses a zero-velocity brake with maximum torque 0.25 N*m; PyBullet VELOCITY_CONTROL targetVelocity=0 opposes wheel motion. Braking remains engaged through T.",
    "force_at_center_of_mass": "Apply +x force to block_1 at its instantaneous center of mass for 0.1 s; no force outside event.",
    "support_acceleration_phases": "support x=0,v=0 until event onset; +a for 0.1s then -a for 0.1s, then stationary; continuous analytic position and velocity.",
}
PUSH_DURATION = Decimal("0.1")
TETHER_DURATION = Decimal("0.2")
PHASE_LENGTH = Decimal("0.1")
# Only checks that an event lasts as long as its law declares; never used to place anything in time.
DURATION_TOLERANCE = Decimal("1e-12")
PHASE_TYPES = {1: "positive_acceleration_phase", -1: "negative_acceleration_phase"}
PHASE_NAMES = {"positive_acceleration_phase": "positive acceleration phase", "negative_acceleration_phase": "negative acceleration phase"}


class LawContradiction(ValueError):
    pass


def _dec(value: Any) -> Decimal:
    if type(value) not in (int, float):
        raise LawContradiction("event times must be numbers")
    return Decimal(str(value))


def apply_laws(
    inp: dict[str, Any],
    events: list[Event],
    ptr: Callable[[str], Pointer],
    vocabulary: dict[str, str],
    episode_id: str,
) -> tuple[list[Event], list[Finding]]:
    """Restate each scheduled intervention by its recognised law; add derived phase events."""
    known = {ev["event_id"]: (ki, ev) for ki, ev in enumerate(inp.get("known_events", []))}
    out: list[Event] = []
    findings: list[Finding] = []
    for event in events:
        if event.role is not EventRole.INTERVENTION or event.id not in known:
            out.append(event)
            continue
        ki, ev = known[event.id]
        try:
            law = _recognise(inp.get("controller", {}), ev, ki, ptr)
        except LawContradiction as exc:
            findings.append(Finding(severity=Severity.ERROR, code="law-contradiction", message=f"event {event.id}: {exc}", episode_id=episode_id))
            out.append(event)
            continue
        if law is None:
            message = f"event {event.id}: no declared law is recognised; its direction, application and phases are left unresolved"
            findings.append(Finding(severity=Severity.INFO, code="law-unrecognized", message=message, episode_id=episode_id))
            out.append(event)
            continue
        label, pointers, phases = law
        out.append(event.model_copy(update={"label": label, "evidence": [*event.evidence, *pointers]}))
        out.extend(phases)
        for phase in phases:
            vocabulary.setdefault(phase.type, PHASE_NAMES[phase.type])
    return out, findings


def _recognise(controller: dict[str, Any], ev: dict[str, Any], ki: int, ptr: Callable[[str], Pointer]):
    """(label, extra evidence, derived phase events) for a recognised law, or None."""
    params = ev.get("parameters", [])
    if ev.get("type") != "scheduled_intervention" or len(params) != 1:
        return None
    mag = params[0]
    equations = controller.get("equations", [])
    declared = controller.get("parameters", [])
    base = f"/input/known_events/{ki}"

    def law(kind: str) -> Pointer:
        return ptr(f"/input/controller/equations/{equations.index(LAWS[kind])}")

    def matches(kind: str, entity: str, unit: str) -> bool:
        return LAWS[kind] in equations and mag.get("entity_id") == entity and mag.get("unit") == unit

    def parameter(entity: str, name: str, unit: str) -> tuple[dict[str, Any], Pointer]:
        hits = [(i, p) for i, p in enumerate(declared) if (p.get("entity_id"), p.get("name"), p.get("unit")) == (entity, name, unit)]
        if len(hits) != 1:
            raise LawContradiction(f"the law needs exactly one declared {name} ({unit}) for {entity}; found {len(hits)}")
        i, p = hits[0]
        return p, ptr(f"/input/controller/parameters/{i}")

    start, end = _dec(ev["start_time"]), _dec(ev["end_time"])

    if matches("additive_joint_torque", "joint_1", "N*m"):
        if mag["value"] != 0.5:
            raise LawContradiction(f"pulse magnitude {mag['value']} contradicts the declared +0.5 N*m")
        pointers = [law("additive_joint_torque")]
        text = (
            "The controller equation declares an additive pulse: +0.5 N*m is added to joint_1's base torque "
            "during the event. This is an increment, not the total or a verified applied torque."
        )
        for i, control in enumerate(controller.get("controls", [])):
            if control.get("entity_id") == "joint_1" and control.get("channel") == "applied_torque":
                pointers.append(ptr(f"/input/controller/controls/{i}"))
                if control.get("frame") != mag.get("frame"):
                    text += (
                        f" The pulse is given in the {mag.get('frame')} frame and the base torque in the "
                        f"{control.get('frame')} frame; how the two relate is not stated, so no total torque is inferred."
                    )
        return text, pointers, []

    if matches("brake_torque_limit", "car", "N*m"):
        p, p_ptr = parameter("car", "brake_torque_limit", "N*m")
        if p["value"] != 0.25 or mag["value"] != p["value"]:
            raise LawContradiction("the brake limit contradicts the declared 0.25 N*m or the event magnitude")
        text = (
            "The controller equation declares zero-velocity braking on each axle from onset, opposing wheel "
            f"motion, with a maximum torque of {number(p['value'])} {p['unit']}; this is a limit, not the braking "
            "torque actually applied. The equation keeps braking engaged to the end of the run."
        )
        return text, [law("brake_torque_limit"), p_ptr], []

    if matches("force_at_center_of_mass", "block_1", "N"):
        p, p_ptr = parameter("block_1", "force", "N")
        if p["value"] != mag["value"] or p.get("frame") != "world":
            raise LawContradiction("the declared push force contradicts the event magnitude or frame")
        if abs(end - start - PUSH_DURATION) > DURATION_TOLERANCE:
            raise LawContradiction(f"the event lasts {end - start} s, not the declared {PUSH_DURATION} s")
        text = (
            f"The controller equation declares a +x force of {number(p['value'])} {p['unit']} ({p['frame']} frame) "
            "on block_1, applied at its instantaneous center of mass for 0.1 s, and no force outside the event. "
            "Other entities are scene context, not targets of the push. This does not show that its effects end with it."
        )
        return text, [law("force_at_center_of_mass"), p_ptr], []

    if matches("support_acceleration_phases", "support", "m/s^2"):
        p, p_ptr = parameter("support", "acceleration", "m/s^2")
        if p["value"] != mag["value"] or type(p["value"]) not in (int, float) or p["value"] <= 0:
            raise LawContradiction("the declared support acceleration contradicts the event magnitude")
        if abs(end - start - TETHER_DURATION) > DURATION_TOLERANCE:
            raise LawContradiction(f"the event lasts {end - start} s, not the declared two phases of {PHASE_LENGTH} s")
        a, unit = number(p["value"]), p["unit"]
        law_ptr = law("support_acceleration_phases")
        text = (
            f"The controller equation declares support acceleration along x: +{a} {unit} for the first 0.1 s of "
            f"the event, then -{a} {unit} until its end, with the support at rest before onset and stationary "
            "afterwards. A stationary support does not show that the load's motion has settled."
        )
        boundary = float(start + PHASE_LENGTH)
        spans = ((1, ev["start_time"], boundary, "the first 0.1 s of the event, from its onset"), (-1, boundary, ev["end_time"], "onset + 0.1 s to the event's end"))
        phases = [
            Event(
                id=f"{ev['event_id']}/phase-{i + 1}",
                type=PHASE_TYPES[sign],
                label=f"Per the controller equation, {when}.",
                role=EventRole.CONTROL,
                entity_ids=["support"],
                t_start=t0,
                t_end=t1,
                parameters=[Quantity(name="acceleration", value=sign * p["value"], unit=unit, frame=p.get("frame"), entity_id="support")],
                scheduled=True,
                provenance=Provenance.DERIVED,
                evidence=[ptr(base), law_ptr, p_ptr],
            )
            for i, (sign, t0, t1, when) in enumerate(spans)
        ]
        return text, [law_ptr, p_ptr], phases

    return None
