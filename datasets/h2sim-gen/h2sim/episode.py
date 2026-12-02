"""Run one scripted H2 episode and record it as an event log plus low-rate readings.

Each arm runs a pick-and-place script (reach, close the hand, lift, carry, open, retreat) as a coroutine
stepped with the simulator, so two arms and the head can act at once. Grasping is simplified: when the hand
closes within GRASP_RADIUS of the object, the object is attached to the palm and follows it kinematically;
when the hand opens or the grip slips, physics takes over again. Events come from the script (skills) and
from fixed rules on the simulator's state (lift-off, falls, landings, contacts). Everything is seeded, so
the same spec gives the same log, and a re-run without a scheduled push is identical up to the push.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from h2sim.robot import Robot, min_jerk
from h2sim.scene import BIN_INNER, BIN_WALL, BINS, SHELF_TOP, Prop, build_model

CARRY_Z = 1.42  # palm height while carrying, at least
CLEARANCE = 0.015  # m between a carried object's bottom and a bin's wall top
GRASP_RADIUS = 0.03  # m: the palm must be this close to the object's axis when the hand closes
GRASP_HEIGHT = 0.05  # m: and at most this far above its top
APPROACH = 0.10  # m above the object's top before descending
AIM_NOISE = 0.006  # m, per axis in the plane; the reach target is the object's centre plus this noise
READ_EVERY = 0.25  # s: object positions are read this often
READ_PALMS = False
MAX_T = 10.0  # s
PUSH_FORCE = 60.0  # N, on the wrist, for PUSH_TIME
PUSH_TIME = 0.15
SLIP_ERROR = 0.05  # rad: a weak grip slips if a push moves the arm this far off its path
SPONTANEOUS_SLIP = 0.35  # chance that a weak grip slips during the carry anyway
ROUND = 4


@dataclass(frozen=True)
class Job:
    side: str  # "left" / "right"
    prop: str
    bin: str
    delay: float = 0.0  # s before this arm starts


@dataclass(frozen=True)
class EpisodeSpec:
    run_id: str
    scenario: str  # base runs and their re-runs share a scenario
    seed: int
    props: tuple[Prop, ...]
    jobs: tuple[Job, ...]
    grip: str = "firm"  # "firm" / "weak"
    push: tuple[str, float] | None = None  # (arm, onset s): a scheduled shove on that wrist
    look: bool = True  # the head tilts to the shelf and turns to the first bin


@dataclass
class Ev:
    id: str
    type: str
    actor: str
    obj: str | None
    start: float
    end: float | None = None  # None: still open; equal to start for a point event
    scheduled: bool = False
    role: str = "occurrence"


@dataclass
class Reading:
    t: float
    entity: str
    quantity: str
    value: float
    unit: str


@dataclass
class EpisodeLog:
    spec: EpisodeSpec
    events: list[Ev] = field(default_factory=list)
    readings: list[Reading] = field(default_factory=list)
    placed: dict[str, str] = field(default_factory=dict)  # prop -> where it came to rest
    duration: float = 0.0
    grasps: list[tuple[str, float, float, bool]] = field(default_factory=list)  # (arm, sideways gap, height above top, held)

    @property
    def in_target(self) -> int:
        return sum(self.placed.get(j.prop) == j.bin for j in self.spec.jobs)

    @property
    def result(self) -> str:
        return "success" if self.in_target == len(self.spec.jobs) else "fail"


class _Run:
    def __init__(self, spec: EpisodeSpec):
        self.spec = spec
        self.m = build_model(list(spec.props))
        self.d = mujoco.MjData(self.m)
        self.robot = Robot(self.m)
        self.rng = np.random.default_rng(spec.seed)
        self.q_des = np.zeros(len(self.robot.qadr))
        self.log = EpisodeLog(spec)
        self.props = {p.name: p for p in spec.props}
        self.attached: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}  # side -> (prop, offset, quat)
        self.falling: dict[str, tuple[Ev, int]] = {}  # prop -> (fall event, steps at rest)
        self.slip_at: dict[str, float] = {}
        self.flags: set[str] = set()
        self.contacts: dict[tuple[str, str], Ev] = {}
        self.counter: dict[str, int] = {}
        self.wrist = {s: self.m.body(f"{s}_wrist_yaw_link").id for s in ("left", "right")}
        self.arm_bodies = {s: {b for b in range(self.m.nbody) if self.m.body(b).name.startswith((f"{s}_shoulder", f"{s}_elbow", f"{s}_wrist"))}
                           for s in ("left", "right")}
        self.furniture = {g: self.m.geom(g).name for g in range(self.m.ngeom) if self.m.geom(g).name.startswith(("shelf", "right_bin", "left_bin"))}
        self.prop_geom = {self.m.geom(f"{p}_geom").id: p for p in self.props}
        self.t0 = 0.0

    # ---------------------------------------------------------------- helpers
    @property
    def t(self) -> float:
        return round(self.d.time - self.t0, 3)

    def uid(self, base: str) -> str:
        n = self.counter.get(base, 0)
        self.counter[base] = n + 1
        return base if n == 0 else f"{base}_{n + 1}"

    def event(self, type_: str, actor: str, obj: str | None, start: float | None = None, end: float | None = ..., **kw) -> Ev:
        start = self.t if start is None else start
        base = type_ if type_.startswith(actor) else f"{actor}_{type_}"
        ev = Ev(self.uid(base), type_, actor, obj, start, start if end is ... else end, **kw)
        self.log.events.append(ev)
        return ev

    def palm(self, side: str) -> np.ndarray:
        return self.d.site(f"{side}_palm").xpos.copy()

    def obj(self, prop: str) -> np.ndarray:
        return self.d.body(prop).xpos.copy()

    def _qadr_free(self, prop: str) -> int:
        return self.m.jnt_qposadr[self.m.joint(f"{prop}_free").id]

    def _vadr_free(self, prop: str) -> int:
        return self.m.jnt_dofadr[self.m.joint(f"{prop}_free").id]

    # ---------------------------------------------------------------- motions (coroutines: one yield per sim step)
    def wait(self, seconds: float):
        for _ in range(int(round(seconds / self.m.opt.timestep))):
            yield

    def move(self, side: str, target: np.ndarray, duration: float):
        q0 = self.q_des.copy()
        q1, _ = self.robot.ik(side, self.d.qpos, self.q_des, target)
        idx = self.robot.arm_idx[side]
        n = max(1, int(round(duration / self.m.opt.timestep)))
        for k in range(1, n + 1):
            self.q_des[idx] = q0[idx] + min_jerk(k / n) * (q1[idx] - q0[idx])
            yield

    def duration(self, side: str, target: np.ndarray) -> float:
        dist = float(np.linalg.norm(target - self.palm(side)))
        return round(float(np.clip(dist / 0.22, 0.6, 2.0) + self.rng.uniform(0.0, 0.2)), 3)

    def skill(self, type_: str, side: str, prop: str | None, steps):
        ev = self.event(type_, f"{side}_arm", prop, end=None)
        yield from steps
        ev.end = self.t
        return ev

    # ---------------------------------------------------------------- scripts
    def arm_job(self, job: Job):
        side, prop = job.side, job.prop
        yield from self.wait(job.delay)
        # top grasp: reach above the object, descend onto its top, close (the grip is simplified, see module doc)
        hh = self.props[prop].half_height
        noise = np.r_[self.rng.normal(0, AIM_NOISE, 2), 0.0]
        above = self.obj(prop) + noise + [0, 0, hh + APPROACH]
        yield from self.skill("reach", side, prop, self.move(side, above, self.duration(side, above)))
        top = self.obj(prop) + noise + [0, 0, hh + 0.005]
        yield from self.skill("descend", side, prop, self.move(side, top, 0.5))
        close = self.event("hand_close", f"{side}_arm", prop, end=None)
        yield from self.wait(0.3)
        close.end = self.t
        gap = self.palm(side) - self.obj(prop)
        held = np.linalg.norm(gap[:2]) <= GRASP_RADIUS and 0.0 < gap[2] - hh < GRASP_HEIGHT
        self.log.grasps.append((side, round(float(np.linalg.norm(gap[:2])), 4), round(float(gap[2] - hh), 4), bool(held)))
        if not held:
            self.event("grasp_missed", f"{side}_arm", prop)
            home = self.palm(side) + np.r_[-0.08, 0.0, 0.06]
            yield from self.skill("retreat", side, None, self.move(side, home, 0.8))
            self.flags.add(f"done:{side}")
            return
        q = self.d.qpos[self._qadr_free(prop) + 3: self._qadr_free(prop) + 7].copy()
        self.attached[side] = (prop, self.obj(prop) - self.palm(side), q)
        self.flags.add(f"lift:{side}")
        # carry and release high enough that the object's bottom clears the bin walls
        release = SHELF_TOP + 0.01 + BIN_WALL + CLEARANCE + 2 * hh + float(self.palm(side)[2] - self.obj(prop)[2] - hh)
        up = self.palm(side) * [1, 1, 0] + [0, 0, max(CARRY_Z, release)]
        yield from self.skill("lift", side, prop, self.move(side, up, 0.8))
        bx, by = BINS[job.bin]
        over = np.array([bx, by, release])
        carry = self.duration(side, over)
        planned_slip = self.spec.grip == "weak" and self.rng.random() < SPONTANEOUS_SLIP
        frac = self.rng.uniform(0.25, 0.75)
        if planned_slip:
            self.slip_at[side] = self.t + frac * carry
        yield from self.skill("transport", side, prop, self.move(side, over, carry))
        if side in self.attached:
            self.event("hand_open", f"{side}_arm", prop, end=round(self.t + 0.2, 3))
            self.detach(side)
            yield from self.wait(0.2)
        home = np.array([0.30, 0.18 if side == "left" else -0.18, 1.42])
        yield from self.skill("retreat", side, None, self.move(side, home, 0.8))
        self.flags.add(f"done:{side}")

    def head(self):
        hp, hy = self.robot.index["head_pitch"], self.robot.index["head_yaw"]
        tilt = self.event("head_tilt", "head", "shelf", end=None)
        for k in range(1, 501):
            self.q_des[hp] = 0.35 * min_jerk(k / 500)
            yield
        tilt.end = self.t
        while not any(f.startswith("lift:") for f in self.flags):
            if all(f"done:{j.side}" in self.flags for j in self.spec.jobs):
                return  # nothing was lifted: no bin to look at
            yield
        side = next(f.split(":")[1] for f in sorted(self.flags) if f.startswith("lift:"))
        job = next(j for j in self.spec.jobs if j.side == side)
        bx, by = BINS[job.bin]
        yaw = float(np.arctan2(by, bx))
        turn = self.event("head_turn", "head", job.bin, end=None)
        for k in range(1, 801):
            self.q_des[hy] = yaw * min_jerk(k / 800)
            yield
        turn.end = self.t

    # ---------------------------------------------------------------- monitors
    def detach(self, side: str, slip: bool = False) -> None:
        prop, _, _ = self.attached.pop(side)
        if slip:
            self.event("slip", f"{side}_arm", prop)
        fall = self.event("falls", prop, None, end=None)
        self.falling[prop] = (fall, 0)

    def before_step(self) -> None:
        t = self.t
        self.d.xfrc_applied[:] = 0
        if self.spec.push:
            side, onset = self.spec.push
            if onset <= t < onset + PUSH_TIME:
                self.d.xfrc_applied[self.wrist[side], 1] = PUSH_FORCE if side == "left" else -PUSH_FORCE
                if "push" not in self.flags:
                    self.flags.add("push")
                    ev = Ev("push", "external_push", f"{side}_arm", None, onset, round(onset + PUSH_TIME, 3), True, "intervention")
                    self.log.events.append(ev)
        for side in list(self.attached):
            err = float(np.linalg.norm(self.d.qpos[self.robot.qadr][self.robot.arm_idx[side]] - self.q_des[self.robot.arm_idx[side]]))
            pushed = self.spec.push and self.spec.push[0] == side and "push" in self.flags
            if self.spec.grip == "weak" and ((pushed and err > SLIP_ERROR) or t >= self.slip_at.get(side, np.inf)):
                self.detach(side, slip=True)
                continue
            prop, offset, quat = self.attached[side]
            a, v = self._qadr_free(prop), self._vadr_free(prop)
            self.d.qpos[a:a + 3] = self.palm(side) + offset
            self.d.qpos[a + 3:a + 7] = quat
            self.d.qvel[v:v + 6] = 0

    def after_step(self) -> None:
        t = self.t
        for prop in self.props:
            lifted = f"lifted:{prop}"
            if lifted not in self.flags and self.obj(prop)[2] > SHELF_TOP + self.props[prop].half_height + 0.02:
                self.flags.add(lifted)
                self.event("lifted_off", prop, "shelf")
        for prop, (fall, still) in list(self.falling.items()):
            v = self._vadr_free(prop)
            speed = float(np.linalg.norm(self.d.qvel[v:v + 3]))
            moving_for = t - fall.start
            still = still + 1 if speed < 0.03 and moving_for > 0.05 else 0  # released objects start at rest
            self.falling[prop] = (fall, still)
            if still >= 100:  # at rest for 0.1 s
                fall.end = round(t - 0.1, 3)
                where = self.where(prop)
                self.log.placed[prop] = where
                self.event("comes_to_rest", prop, where, start=fall.end)
                del self.falling[prop]
        self.track_contacts()

    def where(self, prop: str) -> str:
        x, y, z = self.obj(prop)
        for name, (bx, by) in BINS.items():
            if abs(x - bx) < BIN_INNER + 0.005 and abs(y - by) < BIN_INNER + 0.005 and z < SHELF_TOP + BIN_WALL:
                return name
        return "shelf" if z > SHELF_TOP - 0.02 else "floor"

    def track_contacts(self) -> None:
        now: set[tuple[str, str]] = set()
        for c in self.d.contact[: self.d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            for a, b in ((g1, g2), (g2, g1)):
                body = int(self.m.geom_bodyid[a])
                side = next((s for s, bodies in self.arm_bodies.items() if body in bodies), None)
                if side is None:
                    continue
                if b in self.furniture:
                    now.add((f"{side}_arm", self.furniture[b].split("_wall")[0].split("_floor")[0]))
                elif b in self.prop_geom and not any(p == self.prop_geom[b] for p, _, _ in self.attached.values()):
                    now.add((f"{side}_arm", self.prop_geom[b]))
        for key in now - set(self.contacts):
            self.contacts[key] = self.event("contact", key[0], key[1], end=None)
        for key in set(self.contacts) - now:
            ev = self.contacts.pop(key)
            ev.end = self.t
            if ev.end - ev.start < 0.02:  # a graze shorter than 20 ms is not logged
                self.log.events.remove(ev)

    def read(self) -> None:
        t = self.t
        for prop in self.props:
            for axis, v in zip("xyz", self.obj(prop)):
                self.log.readings.append(Reading(t, prop, f"position_{axis}", round(float(v), ROUND), "m"))
        if READ_PALMS:  # off: palm readings would outnumber everything else and turn the log back into a time series
            for side in ("left", "right"):
                for axis, v in zip("xyz", self.palm(side)):
                    self.log.readings.append(Reading(t, f"{side}_arm", f"palm_{axis}", round(float(v), ROUND), "m"))

    # ---------------------------------------------------------------- main loop
    def run(self) -> EpisodeLog:
        for _ in range(300):  # settle the objects onto the shelf before the log starts
            self.robot.apply(self.d, self.q_des)
            mujoco.mj_step(self.m, self.d)
        self.t0 = self.d.time
        coros = [self.arm_job(j) for j in self.spec.jobs] + ([self.head()] if self.spec.look else [])
        every = int(round(READ_EVERY / self.m.opt.timestep))
        step, done_at = 0, None
        while self.t < MAX_T:
            if step % every == 0:
                self.read()
            for c in list(coros):
                try:
                    next(c)
                except StopIteration:
                    coros.remove(c)
            self.before_step()
            self.robot.apply(self.d, self.q_des)
            mujoco.mj_step(self.m, self.d)
            self.after_step()
            step += 1
            if not coros and not self.falling and not self.attached:
                done_at = self.t if done_at is None else done_at
                if self.t - done_at >= 0.3:
                    break
        else:
            self.event("timeout", "robot", None)
        if step % every:
            self.read()
        for ev in [*self.contacts.values(), *(f for f, _ in self.falling.values())]:
            ev.end = self.t
        for p in self.props:
            self.log.placed.setdefault(p, self.where(p))
        self.log.duration = self.t
        self.log.events.sort(key=lambda e: (e.start, e.id))
        return self.log


def run_episode(spec: EpisodeSpec) -> EpisodeLog:
    return _Run(spec).run()
