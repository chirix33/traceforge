"""Day-1 checks: model loads fixed in place, joint order matches the SDK, PD holds a pose, IK reaches.

Run: .venv/Scripts/python.exe scripts/day1_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import mink
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from h2sim.scene import ARMS, SDK_JOINTS, build_model, sdk_actuator_ids  # noqa: E402

KP = {"arm": 140.0, "wrist": 50.0, "other": 300.0}
KD = {"arm": 3.0, "wrist": 2.0, "other": 5.0}


def gains(name: str) -> tuple[float, float]:
    kind = "wrist" if "wrist" in name else "arm" if any(k in name for k in ("shoulder", "elbow")) else "other"
    return KP[kind], KD[kind]


class PD:
    """Joint-space PD with gravity/Coriolis compensation, one target per SDK index."""

    def __init__(self, model: mujoco.MjModel):
        self.m = model
        self.act = sdk_actuator_ids(model)
        self.jnt = [model.actuator_trnid[a, 0] for a in self.act]
        self.qadr = np.array([model.jnt_qposadr[j] for j in self.jnt])
        self.vadr = np.array([model.jnt_dofadr[j] for j in self.jnt])
        self.kp = np.array([gains(n)[0] for n in SDK_JOINTS])
        self.kd = np.array([gains(n)[1] for n in SDK_JOINTS])
        self.lo, self.hi = model.actuator_ctrlrange[self.act].T

    def apply(self, d: mujoco.MjData, q_des: np.ndarray) -> None:
        q, qd = d.qpos[self.qadr], d.qvel[self.vadr]
        tau = self.kp * (q_des - q) - self.kd * qd + d.qfrc_bias[self.vadr]
        d.ctrl[self.act] = np.clip(tau, self.lo, self.hi)


def check_order(m: mujoco.MjModel) -> None:
    print("== joint order ==")
    acts = sdk_actuator_ids(m)
    bad = [(i, n, m.actuator(a).name) for i, (n, a) in enumerate(zip(SDK_JOINTS, acts)) if a != i]
    print(f"actuators: {m.nu}; SDK names found: {len(acts)}; actuator index != SDK index: {bad or 'none'}")
    for i, a in enumerate(acts):
        jn = m.joint(m.actuator_trnid[a, 0]).name
        assert jn == SDK_JOINTS[i] + "_joint", (i, jn)
    qorder = [m.joint(j).name.removesuffix("_joint") for j in range(m.njnt)]
    moved = [(n, qorder.index(n)) for i, n in enumerate(SDK_JOINTS) if qorder.index(n) != i]
    print(f"nq={m.nq} nv={m.nv}; qpos slot != SDK index for: {moved}")


def check_hold(m: mujoco.MjModel, pd: PD) -> None:
    print("== hold zero pose for 2 s ==")
    d = mujoco.MjData(m)
    target = np.zeros(len(SDK_JOINTS))
    for _ in range(2000):
        pd.apply(d, target)
        mujoco.mj_step(m, d)
    err = np.abs(d.qpos[pd.qadr] - target)
    print(f"max joint error {err.max():.4f} rad at {SDK_JOINTS[int(err.argmax())]}")


def check_single_joints(m: mujoco.MjModel, pd: PD) -> None:
    print("== move one SDK index at a time (+0.2 rad, 0.5 s) ==")
    wrong = []
    for i, name in enumerate(SDK_JOINTS):
        d = mujoco.MjData(m)
        target = np.zeros(len(SDK_JOINTS))
        lo, hi = m.jnt_range[pd.jnt[i]]
        target[i] = 0.2 if hi >= 0.2 else lo / 2
        for _ in range(500):
            pd.apply(d, target)
            mujoco.mj_step(m, d)
        moved = int(np.abs(d.qpos[pd.qadr]).argmax())
        if moved != i:
            wrong.append((i, name, SDK_JOINTS[moved]))
    print(f"indices that moved the wrong joint: {wrong or 'none'}")


def check_reach(m: mujoco.MjModel, pd: PD) -> None:
    print("== IK reach with mink (arm joints only), then PD tracking ==")
    cfg = mink.Configuration(m)
    for side, sign in (("right", -1), ("left", 1)):
        arm_dofs = {int(m.jnt_dofadr[m.joint(f"{n}_joint").id]) for n in ARMS[side]}
        freeze = mink.DofFreezingTask(m, dof_indices=[v for v in range(m.nv) if v not in arm_dofs])
        task = mink.FrameTask(f"{side}_palm", "site", position_cost=1.0, orientation_cost=0.0)
        limits = [mink.ConfigurationLimit(m)]
        ok, total, track = 0, 0, []
        # Grid inside the sampled workspace: the shoulder is at z 1.68 and the arm reaches about 0.58 m,
        # so the work surface is a shelf at about 1.25 m with the pelvis fixed at 1.2 m.
        for x in (0.25, 0.32, 0.40):
            for y in (0.05, 0.20, 0.35):
                for z in (1.28, 1.33, 1.38):
                    total += 1
                    goal = np.array([x, sign * y, z])
                    cfg.update(np.zeros(m.nq))
                    task.set_target(mink.SE3.from_translation(goal))
                    for _ in range(300):
                        v = mink.solve_ik(cfg, [task], 0.02, "daqp", 1e-3, limits=limits, constraints=[freeze])
                        cfg.integrate_inplace(v, 0.02)
                    err = np.linalg.norm(cfg.data.site(f"{side}_palm").xpos - goal)
                    if err < 0.01:
                        ok += 1
                        d = mujoco.MjData(m)
                        q_des = cfg.q[pd.qadr].copy()
                        for _ in range(1500):
                            pd.apply(d, q_des)
                            mujoco.mj_step(m, d)
                        track.append(np.linalg.norm(d.site(f"{side}_palm").xpos - goal))
        msg = f"max PD tracking error {max(track) * 100:.1f} cm" if track else "no reachable targets"
        print(f"{side}: IK reached {ok}/{total} grid targets within 1 cm; {msg}")


def main() -> None:
    m = build_model()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    print(f"mujoco {mujoco.__version__}; bodies {m.nbody}; pelvis fixed at {d.body('pelvis').xpos.round(3)}")
    for side in ("left", "right"):
        print(f"{side} palm at zero pose: {d.site(f'{side}_palm').xpos.round(3)}")
    pd = PD(m)
    check_order(m)
    check_hold(m, pd)
    check_single_joints(m, pd)
    check_reach(m, pd)


if __name__ == "__main__":
    main()
