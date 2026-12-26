"""A Unitree Go1 that walks where it is told, wearing a round belt it can push with.

The robot and its walking policy come from MuJoCo Playground and are used as they are (see
assets/go1/README.md). The policy takes a velocity command and knows nothing about pushing. The
belt stands in for gym-pusht's hand: a circle, with no friction, whichever way the dog faces.
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime

ASSETS = Path(__file__).resolve().parents[2] / "assets" / "go1"
MENAGERIE_MESHES = "../../../../mujoco_menagerie/unitree_go1/assets/"
SIM_DT = 0.004
CONTROL_STEPS = 5  # the policy acts every 0.02 s
ACTION_SCALE = 0.5
STAND = np.array([0.1, 0.9, -1.8, -0.1, 0.9, -1.8] * 2)
STAND_HEIGHT = 0.278
# The largest forward, sideways and turning commands the policy was trained on.
COMMAND_LIMITS = np.array([1.5, 0.8, 1.2])

BELT_RADIUS = 0.36
BELT_HALF_HEIGHT = 0.05
# Contact bits. The floor is 1 and the feet only meet the floor. Belts and loads share bit 2.
FLOOR_BIT, PUSH_BIT = 1, 2

onnxruntime.disable_telemetry_events()


def world() -> mujoco.MjSpec:
    """An empty floor with the solver settings the walking policy was trained with."""
    spec = mujoco.MjSpec()
    spec.option.timestep = SIM_DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.01],
        contype=FLOOR_BIT,
        conaffinity=0,
        priority=1,
        friction=[0.6, 0.005, 0.0001],
        condim=3,
        rgba=[0.93, 0.91, 0.87, 1],
    )
    spec.worldbody.add_light(pos=[0, 0, 6], dir=[0.2, 0.2, -1], castshadow=True)
    return spec


def add_dog(spec: mujoco.MjSpec, prefix: str, belt_rgba=(0.84, 0.35, 0.19, 1.0)) -> None:
    text = (ASSETS / "go1_mjx_feetonly.xml").read_text(encoding="utf-8")
    text = text.replace(MENAGERIE_MESHES, f"{ASSETS / 'meshes'}/")
    dog = mujoco.MjSpec.from_string(text)
    dog.option.iterations, dog.option.ls_iterations = (
        spec.option.iterations,
        spec.option.ls_iterations,
    )
    dog.body("trunk").add_geom(
        name="belt",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[BELT_RADIUS, BELT_HALF_HEIGHT, 0],
        contype=PUSH_BIT,
        conaffinity=PUSH_BIT,
        priority=3,
        condim=1,
        mass=0.2,
        rgba=list(belt_rgba),
    )
    spec.attach(dog, frame=spec.worldbody.add_frame(), prefix=prefix)


class Dog:
    """Drives one dog of a compiled model. Several dogs can share the model under other prefixes."""

    def __init__(self, model: mujoco.MjModel, prefix: str) -> None:
        self._model = model
        legs = [
            f"{leg}_{part}" for leg in ("FR", "FL", "RR", "RL") for part in ("hip", "thigh", "calf")
        ]
        joints = [model.joint(f"{prefix}{name}_joint") for name in legs]
        self._qpos = np.array([joint.qposadr[0] for joint in joints])
        self._qvel = np.array([joint.dofadr[0] for joint in joints])
        self._ctrl = np.array([model.actuator(f"{prefix}{name}").id for name in legs])
        trunk = model.body(f"{prefix}trunk")
        self._trunk = trunk.id
        self._root = int(model.joint(int(trunk.jntadr[0])).qposadr[0])
        self._imu = model.site(f"{prefix}imu").id
        self._sensors = [f"{prefix}local_linvel", f"{prefix}gyro"]
        self.belt = model.geom(f"{prefix}belt").id
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        self._policy = onnxruntime.InferenceSession(
            str(ASSETS / "walk.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self._last_action = np.zeros(12, dtype=np.float32)

    def place(self, data: mujoco.MjData, x: float, y: float, yaw: float) -> None:
        half = yaw / 2
        data.qpos[self._root : self._root + 7] = [
            x, y, STAND_HEIGHT, math.cos(half), 0, 0, math.sin(half),
        ]  # fmt: skip
        data.qpos[self._qpos] = STAND
        data.ctrl[self._ctrl] = STAND
        self._last_action = np.zeros(12, dtype=np.float32)

    def walk(self, data: mujoco.MjData, command: np.ndarray) -> None:
        """Set the leg targets for the next 0.02 s. `command` is forward, left (m/s), turn (rad/s)."""
        down = data.site_xmat[self._imu].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        observation = np.hstack(
            [
                *(data.sensor(name).data for name in self._sensors),
                down,
                data.qpos[self._qpos] - STAND,
                data.qvel[self._qvel],
                self._last_action,
                np.clip(command, -COMMAND_LIMITS, COMMAND_LIMITS),
            ]
        ).astype(np.float32)
        self._last_action = self._policy.run(None, {"obs": observation[None]})[0][0]
        data.ctrl[self._ctrl] = self._last_action * ACTION_SCALE + STAND

    def position(self, data: mujoco.MjData) -> np.ndarray:
        return data.xpos[self._trunk][:2].copy()

    def yaw(self, data: mujoco.MjData) -> float:
        rotation = data.xmat[self._trunk]
        return math.atan2(rotation[3], rotation[0])

    def fallen(self, data: mujoco.MjData) -> bool:
        """Tipped past 60 degrees, or the trunk down near the floor."""
        return bool(data.xmat[self._trunk][8] < 0.5 or data.xpos[self._trunk][2] < 0.15)


def push_force(model: mujoco.MjModel, data: mujoco.MjData, geom: int) -> np.ndarray:
    """The world-frame contact force on `geom`, in newtons."""
    total, wrench = np.zeros(3), np.zeros(6)
    for index in range(data.ncon):
        contact = data.contact[index]
        if geom not in (contact.geom1, contact.geom2):
            continue
        mujoco.mj_contactForce(model, data, index, wrench)
        force = contact.frame.reshape(3, 3).T @ wrench[:3]  # on geom2
        total += force if contact.geom2 == geom else -force
    return total
