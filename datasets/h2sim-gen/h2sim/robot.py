"""Joint control for the fixed-base H2: PD with gravity compensation, and palm IK with mink."""

from __future__ import annotations

import mink
import mujoco
import numpy as np

from h2sim.scene import ARMS, SDK_JOINTS, sdk_actuator_ids

# Gains from Unitree's xr_teleoperate for H2 arms and wrists; legs, waist and head held stiffly.
KP = {"arm": 140.0, "wrist": 50.0, "other": 300.0}
KD = {"arm": 3.0, "wrist": 2.0, "other": 5.0}


def _kind(name: str) -> str:
    return "wrist" if "wrist" in name else "arm" if any(k in name for k in ("shoulder", "elbow")) else "other"


class Robot:
    def __init__(self, model: mujoco.MjModel):
        self.m = model
        self.act = sdk_actuator_ids(model)
        self.jnt = [int(model.actuator_trnid[a, 0]) for a in self.act]
        self.qadr = np.array([model.jnt_qposadr[j] for j in self.jnt])
        self.vadr = np.array([model.jnt_dofadr[j] for j in self.jnt])
        self.kp = np.array([KP[_kind(n)] for n in SDK_JOINTS])
        self.kd = np.array([KD[_kind(n)] for n in SDK_JOINTS])
        self.lo, self.hi = model.actuator_ctrlrange[self.act].T
        self.index = {n: i for i, n in enumerate(SDK_JOINTS)}  # SDK index by joint name
        self.arm_idx = {s: [self.index[n] for n in ARMS[s]] for s in ARMS}
        self.cfg = mink.Configuration(model)
        self.limits = [mink.ConfigurationLimit(model)]
        self._freeze = {}
        for side in ARMS:
            arm_dofs = {int(model.jnt_dofadr[model.joint(f"{n}_joint").id]) for n in ARMS[side]}
            self._freeze[side] = mink.DofFreezingTask(model, dof_indices=[v for v in range(model.nv) if v not in arm_dofs])
        self._task = {s: mink.FrameTask(f"{s}_palm", "site", position_cost=1.0, orientation_cost=0.0) for s in ARMS}
        self._posture = mink.PostureTask(model, cost=1e-3)

    def apply(self, d: mujoco.MjData, q_des: np.ndarray, torque_cap: float | None = None) -> np.ndarray:
        """PD + gravity compensation toward q_des (SDK order). Returns the commanded torques."""
        q, qd = d.qpos[self.qadr], d.qvel[self.vadr]
        tau = self.kp * (q_des - q) - self.kd * qd + d.qfrc_bias[self.vadr]
        tau = np.clip(tau, self.lo, self.hi)
        d.ctrl[self.act] = tau
        return tau

    def joints(self, d: mujoco.MjData) -> np.ndarray:
        return d.qpos[self.qadr].copy()

    def ik(self, side: str, q_full: np.ndarray, q_des: np.ndarray, target: np.ndarray, iters: int = 250) -> tuple[np.ndarray, float]:
        """Arm joint angles (SDK order, whole vector returned) putting the palm at target, starting from q_des.
        q_full is the current model qpos (objects included); only this arm's joints move. Returns (q, error m)."""
        q = q_full.copy()
        q[self.qadr] = q_des
        self.cfg.update(q)
        self._task[side].set_target(mink.SE3.from_translation(np.asarray(target, float)))
        self._posture.set_target(q)
        for _ in range(iters):
            v = mink.solve_ik(self.cfg, [self._task[side], self._posture], 0.02, "daqp", 1e-3,
                              limits=self.limits, constraints=[self._freeze[side]])
            self.cfg.integrate_inplace(v, 0.02)
        err = float(np.linalg.norm(self.cfg.data.site(f"{side}_palm").xpos - target))
        out = q_des.copy()
        out[self.arm_idx[side]] = self.cfg.q[self.qadr][self.arm_idx[side]]
        return out, err


def min_jerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5
