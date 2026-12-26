"""The desk-top policy's world, blown up to the size of a dog.

A pushed T that stops the moment it is let go has no natural size or speed: make everything larger
and slower and it behaves the same. So the policy keeps thinking in gym-pusht's pixels and tenths of
a second while the dog moves in metres and seconds. The belt is as wide, next to the T, as
gym-pusht's hand.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from compass.dog import (
    BELT_RADIUS,
    COMMAND_LIMITS,
    CONTROL_STEPS,
    FLOOR_BIT,
    PUSH_BIT,
    SIM_DT,
    Dog,
    add_dog,
    world,
)
from compass.env_ops import AGENT_RADIUS, DEFAULT_GOAL, Pose
from compass.geometry import t_corners, t_polygon

METRES_PER_PX = BELT_RADIUS / AGENT_RADIUS
SLOWDOWN = 5.0
CENTRE_PX = np.array([256.0, 256.0])
# gym-pusht's hand settles at a speed of k_p / k_v = 5 per second times its distance to the target.
APPROACH_RATE = 5.0

LOAD_MASS = 1.5
LOAD_FRICTION = 0.3
LOAD_HEIGHT = 0.4
# (centre, half size) in px of the T's bar and stem, in the T's own frame.
T_BOXES = (((0.0, 15.0), (60.0, 15.0)), ((0.0, 75.0), (15.0, 45.0)))

# How much harder the dog tries, per m/s it falls short. Without it a small push cannot beat the
# load's friction: see gate D1.
FOOTING = 2.0
SPEED_MEMORY = 0.3  # s, smooths the sway of the gait out of the measured speed
TURN_RATE = 2.0


def to_px(metres: np.ndarray) -> np.ndarray:
    return np.asarray(metres) / METRES_PER_PX + CENTRE_PX


def to_metres(px: np.ndarray) -> np.ndarray:
    return (np.asarray(px) - CENTRE_PX) * METRES_PER_PX


def build(goal: Pose = DEFAULT_GOAL) -> mujoco.MjModel:
    return describe(goal).compile()


def describe(goal: Pose = DEFAULT_GOAL) -> mujoco.MjSpec:
    """One dog, one T, and the goal painted on the floor."""
    spec = world()
    add_dog(spec, "a_")
    load = spec.worldbody.add_body(name="load")
    load.add_freejoint(name="load")
    areas = [half[0] * half[1] for _, half in T_BOXES]
    for index, (center, half) in enumerate(T_BOXES):
        size = [half[0] * METRES_PER_PX, half[1] * METRES_PER_PX, LOAD_HEIGHT / 2]
        load.add_geom(
            name=f"load_{index}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[center[0] * METRES_PER_PX, center[1] * METRES_PER_PX, LOAD_HEIGHT / 2],
            size=size,
            mass=LOAD_MASS * areas[index] / sum(areas),
            contype=PUSH_BIT,
            conaffinity=PUSH_BIT | FLOOR_BIT,
            priority=2,
            condim=3,
            friction=[LOAD_FRICTION, 0.005, 0.0001],
            rgba=[0.44, 0.51, 0.59, 1],
        )
        mark = spec.worldbody.add_geom(
            name=f"goal_{index}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[size[0], size[1], 0.002],
            contype=0,
            conaffinity=0,
            rgba=[0.75, 0.85, 0.72, 1],
        )
        turn = np.array(
            [[math.cos(goal[2]), -math.sin(goal[2])], [math.sin(goal[2]), math.cos(goal[2])]]
        )
        place = to_metres(np.array(goal[:2]) + turn @ np.array(center))
        mark.pos = [place[0], place[1], 0.002]
        mark.quat = [math.cos(goal[2] / 2), 0, 0, math.sin(goal[2] / 2)]
    return spec


class Yard:
    """One dog and one T. Speaks pixels to the policy, like `Ring2D`."""

    def __init__(self, model: mujoco.MjModel, hand_px: np.ndarray, t_pose: Pose) -> None:
        self.model, self.data = model, mujoco.MjData(model)
        self.dog = Dog(model, "a_")
        self._load = int(model.joint("load").qposadr[0])
        x, y = to_metres(np.array(t_pose[:2]))
        half = t_pose[2] / 2
        self.data.qpos[self._load : self._load + 7] = [
            x, y, 0.0, math.cos(half), 0, 0, math.sin(half),
        ]  # fmt: skip
        start = to_metres(np.asarray(hand_px))
        away = to_metres(self._centre_px(t_pose)) - start
        self.dog.place(self.data, start[0], start[1], math.atan2(away[1], away[0]))
        mujoco.mj_forward(model, self.data)
        self._speed = np.zeros(2)
        self.fell = False
        self.shove = np.zeros(2)  # N, somebody's hand on the dog's trunk, in world axes

    def save(self) -> np.ndarray:
        """Everything needed to carry on from this moment, as one vector."""
        state = np.zeros(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(self.model, self.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        return np.hstack([self._speed, self.dog.last_action, state])

    def restore(self, saved: np.ndarray) -> None:
        self._speed = saved[:2].copy()
        self.dog.last_action = saved[2:14].astype(np.float32)
        mujoco.mj_setState(self.model, self.data, saved[14:], mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(self.model, self.data)
        self.fell = False

    def t_pose(self) -> Pose:
        x, y = to_px(self.data.qpos[self._load : self._load + 2])
        w, z = self.data.qpos[self._load + 3], self.data.qpos[self._load + 6]
        return (float(x), float(y), 2 * math.atan2(z, w))

    def hand_px(self) -> np.ndarray:
        return to_px(self.dog.position(self.data))

    def observe(self) -> tuple[np.ndarray, np.ndarray]:
        return self.hand_px(), t_corners(self.t_pose()).reshape(-1)

    def coverage(self, goal: Pose) -> float:
        target = t_polygon(goal)
        return float(target.intersection(t_polygon(self.t_pose())).area / target.area)

    def step(self, target_px: np.ndarray, after_control=None) -> None:
        """One policy step: 0.1 s for the policy, `SLOWDOWN` times that for the dog."""
        target = to_metres(np.asarray(target_px))
        period = CONTROL_STEPS * SIM_DT
        for _ in range(round(0.1 * SLOWDOWN / period)):
            before = self.dog.position(self.data)
            if not self.fell:
                self.dog.walk(self.data, self._command(target, before))
            self.data.xfrc_applied[self.dog.trunk, :2] = self.shove
            for _ in range(CONTROL_STEPS):
                mujoco.mj_step(self.model, self.data)
            moved = (self.dog.position(self.data) - before) / period
            self._speed += (moved - self._speed) * period / SPEED_MEMORY
            self.fell = self.fell or self.dog.fallen(self.data)
            if after_control is not None:
                after_control(self)

    def _command(self, target: np.ndarray, position: np.ndarray) -> np.ndarray:
        """Walk at the speed the hand would have, and lean in when something holds the dog back."""
        wanted = APPROACH_RATE / SLOWDOWN * (target - position)
        wanted = wanted + FOOTING * (wanted - self._speed)
        yaw = self.dog.yaw(self.data)
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        left = np.array([-forward[1], forward[0]])
        planar = np.array([wanted @ forward, wanted @ left])
        planar /= max(1.0, float(np.max(np.abs(planar) / COMMAND_LIMITS[:2])))
        towards = to_metres(self._centre_px(self.t_pose())) - position
        off = math.atan2(towards[1], towards[0]) - yaw
        off = math.atan2(math.sin(off), math.cos(off))
        return np.array([*planar, np.clip(TURN_RATE * off, -COMMAND_LIMITS[2], COMMAND_LIMITS[2])])

    @staticmethod
    def _centre_px(t_pose: Pose) -> np.ndarray:
        return t_corners(t_pose).mean(axis=0)
