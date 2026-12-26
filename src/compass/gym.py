"""How the film looks. Only looks: nothing here touches anything.

A white floor, the T as an exercise mat, the goal as tape, and the dog's belt as a hula hoop.
Adding these shapes leaves the joints as they are, so recorded takes replay unchanged.
"""

from __future__ import annotations

import itertools
import math

import mujoco
import numpy as np

from compass.dog import BELT_RADIUS
from compass.env_ops import DEFAULT_GOAL, Pose
from compass.geometry import t_outline
from compass.yard import T_BOXES, describe, to_metres

# Paul Tol's "bright" scheme, which stays apart for colour-blind viewers.
MAT, TAPE, HOOP, HAND = "#4477AA", "#228833", "#EE6677", "#CCBB44"
FLOOR, OLD_TAPE = "#FFFFFF", "#BBBBBB"
TAPE_HALF_WIDTH = 0.045
HOOP_THICKNESS = 0.018


def model(goal: Pose = DEFAULT_GOAL, width: int = 1920, height: int = 1080) -> mujoco.MjModel:
    spec = describe(goal)
    spec.geom("floor").rgba = _rgba(FLOOR)
    if goal != DEFAULT_GOAL:
        _tape(spec, DEFAULT_GOAL, "old", OLD_TAPE)
    _tape(spec, goal, "tape", TAPE)
    _hoop(spec)
    for index in range(len(T_BOXES)):
        spec.geom(f"load_{index}").rgba = _rgba(MAT)
        spec.delete(spec.geom(f"goal_{index}"))
    for light in list(spec.lights):  # the robot brings a spotlight of its own
        spec.delete(light)
    spec.worldbody.add_light(
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[0, 0, 8],
        dir=[0.35, 0.45, -1.0],
        diffuse=[0.52, 0.52, 0.52],
        specular=[0.05, 0.05, 0.05],
        castshadow=True,
    )
    built = spec.compile()
    built.vis.headlight.ambient[:] = 0.5
    built.vis.headlight.diffuse[:] = 0.18
    built.vis.headlight.specular[:] = 0.0
    built.vis.global_.offwidth, built.vis.global_.offheight = width, height
    built.vis.quality.shadowsize = 8192
    built.vis.quality.offsamples = 8
    built.stat.extent = 8.0
    return built


def add_hand(scene: mujoco.MjvScene, model, data, shove: np.ndarray) -> None:
    """A forearm and an open hand flat against the dog, on the side it is pushed from."""
    size = float(np.linalg.norm(shove))
    if size < 1e-6:
        return
    aim = np.array([shove[0] / size, shove[1] / size, 0.0])
    side, up = np.array([-aim[1], aim[0], 0.0]), np.array([0.0, 0.0, 1.0])
    palm = data.xpos[model.body("a_trunk").id] + 0.06 * up - 0.16 * aim
    capsule = mujoco.mjtGeom.mjGEOM_CAPSULE
    _segment(scene, capsule, 0.06, palm - 0.04 * aim - 0.03 * up, palm - 0.95 * aim + 0.55 * up)
    for spread in (-0.07, -0.024, 0.024, 0.07):
        root = palm + spread * side
        _segment(scene, capsule, 0.025, root - 0.07 * up, root + 0.17 * up + 0.4 * spread * side)
    _segment(scene, capsule, 0.026, palm - 0.05 * side, palm - 0.17 * side + 0.08 * up)


def _segment(scene: mujoco.MjvScene, kind, radius: float, start, end) -> None:
    geom = scene.geoms[scene.ngeom]
    colour = np.array(_rgba(HAND), dtype=np.float32)
    mujoco.mjv_initGeom(geom, kind, np.zeros(3), np.zeros(3), np.zeros(9), colour)
    mujoco.mjv_connector(geom, kind, radius, start, end)
    scene.ngeom += 1


def _tape(spec: mujoco.MjSpec, goal: Pose, name: str, colour: str) -> None:
    corners = to_metres(t_outline(goal))
    for index, (start, end) in enumerate(itertools.pairwise(corners)):
        middle, along = (start + end) / 2, end - start
        length, turn = float(np.hypot(*along)), math.atan2(along[1], along[0])
        spec.worldbody.add_geom(
            name=f"{name}_{index}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[middle[0], middle[1], 0.002 if name == "old" else 0.004],
            quat=[math.cos(turn / 2), 0, 0, math.sin(turn / 2)],
            size=[length / 2 + TAPE_HALF_WIDTH, TAPE_HALF_WIDTH, 0.002],
            contype=0,
            conaffinity=0,
            rgba=_rgba(colour),
        )


def _hoop(spec: mujoco.MjSpec, pieces: int = 40) -> None:
    trunk = spec.body("a_trunk")
    spec.geom("a_belt").rgba = [0, 0, 0, 0]
    ring = BELT_RADIUS - HOOP_THICKNESS
    for index in range(pieces):
        ends = [2 * math.pi * (index + step) / pieces for step in (0, 1)]
        points = [[ring * math.cos(angle), ring * math.sin(angle), 0.0] for angle in ends]
        trunk.add_geom(
            name=f"hoop_{index}",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[*points[0], *points[1]],
            size=[HOOP_THICKNESS, 0, 0],
            contype=0,
            conaffinity=0,
            mass=0,
            rgba=_rgba(HOOP),
        )


def _rgba(code: str) -> list[float]:
    return [int(code[i : i + 2], 16) / 255 for i in (1, 3, 5)] + [1.0]
