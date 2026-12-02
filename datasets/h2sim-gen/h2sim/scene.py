"""Build the H2 scene used for dataset generation.

Unitree's H2 model (vendor/unitree_mujoco/unitree_robots/h2) is loaded unchanged, then edited in memory:
the floating base is removed so the pelvis is fixed in place (a virtual crane, no balance needed),
a palm point is added to each wrist because the model has no hands, and a shelf, two bins and the
episode's objects are added. The arms reach about 0.58 m from shoulders at 1.68 m, so the work
surface is a shelf whose top is at SHELF_TOP.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
H2_SCENE = ROOT / "vendor" / "unitree_mujoco" / "unitree_robots" / "h2" / "scene.xml"

# Unitree SDK motor order (rt/lowcmd index -> joint). The model's actuators follow it; its qpos does not
# (the head comes before the arms there), so joints are always looked up by name.
SDK_JOINTS = [
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_roll", "left_ankle_pitch",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_roll", "right_ankle_pitch",
    "waist_yaw", "waist_roll", "waist_pitch",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
    "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
    "head_pitch", "head_yaw",
]
ARMS = {side: [f"{side}_{j}" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                                         "wrist_roll", "wrist_pitch", "wrist_yaw")] for side in ("left", "right")}
PALM_OFFSET = 0.08  # metres beyond the wrist, along the forearm direction

SHELF_TOP = 1.25
SHELF_CENTER = (0.42, 0.0)
SHELF_HALF = (0.17, 0.55)
BIN_INNER = 0.06  # half-width of a bin's floor
BIN_WALL = 0.06  # wall height
BINS = {"right_bin": (0.33, -0.36), "left_bin": (0.33, 0.36)}


@dataclass(frozen=True)
class Prop:
    """A graspable object on the shelf."""

    name: str
    shape: str  # "cylinder" or "box"
    size: tuple[float, float]  # cylinder: radius, half-height; box: half-width, half-height
    mass: float
    x: float
    y: float

    @property
    def half_height(self) -> float:
        return self.size[1]


def _forearm_dir(model: mujoco.MjModel, side: str) -> np.ndarray:
    """Forearm direction in the wrist_yaw link's own frame, measured at the zero pose."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    elbow = data.body(f"{side}_elbow_link").xpos
    wrist = model.body(f"{side}_wrist_yaw_link").id
    world_dir = data.xpos[wrist] - elbow
    world_dir /= np.linalg.norm(world_dir)
    return data.xmat[wrist].reshape(3, 3).T @ world_dir


def build_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(H2_SCENE))
    spec.delete(spec.joint("floating_base_joint"))
    probe = spec.copy().compile()
    for side in ("left", "right"):
        d = _forearm_dir(probe, side)
        wrist = spec.body(f"{side}_wrist_yaw_link")
        wrist.add_site(name=f"{side}_palm", pos=(d * PALM_OFFSET).tolist(), size=[0.015, 0, 0], rgba=[1, 0.5, 0, 1])
    return spec


def _box(body, name, center, half, rgba):
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(center), size=list(half), rgba=rgba)


def add_furniture(spec: mujoco.MjSpec) -> None:
    world = spec.worldbody
    cx, cy = SHELF_CENTER
    _box(world, "shelf", (cx, cy, SHELF_TOP - 0.025), (SHELF_HALF[0], SHELF_HALF[1], 0.025), [0.55, 0.45, 0.35, 1])
    t, w, h = 0.005, BIN_INNER, BIN_WALL
    for name, (bx, by) in BINS.items():
        z = SHELF_TOP
        _box(world, f"{name}_floor", (bx, by, z + t), (w + t, w + t, t), [0.2, 0.4, 0.7, 1])
        for k, (dx, dy, hx, hy) in enumerate([(w + t, 0, t, w + t), (-w - t, 0, t, w + t), (0, w + t, w + t, t), (0, -w - t, w + t, t)]):
            _box(world, f"{name}_wall{k}", (bx + dx, by + dy, z + 2 * t + h / 2), (hx, hy, h / 2), [0.2, 0.4, 0.7, 0.6])


def add_prop(spec: mujoco.MjSpec, p: Prop) -> None:
    body = spec.worldbody.add_body(name=p.name, pos=[p.x, p.y, SHELF_TOP + p.half_height + 0.001])
    body.add_freejoint(name=f"{p.name}_free")
    gtype = mujoco.mjtGeom.mjGEOM_CYLINDER if p.shape == "cylinder" else mujoco.mjtGeom.mjGEOM_BOX
    size = [p.size[0], p.size[1], 0] if p.shape == "cylinder" else [p.size[0], p.size[0], p.size[1]]
    body.add_geom(name=f"{p.name}_geom", type=gtype, size=size, mass=p.mass, rgba=[0.85, 0.2, 0.2, 1],
                  friction=[1.0, 0.01, 0.001])


def build_model(props: list[Prop] | None = None) -> mujoco.MjModel:
    spec = build_spec()
    if props is not None:
        add_furniture(spec)
        for p in props:
            add_prop(spec, p)
    return spec.compile()


def sdk_actuator_ids(model: mujoco.MjModel) -> list[int]:
    """Actuator id for each SDK index; raises if a name is missing."""
    return [model.actuator(name).id for name in SDK_JOINTS]
