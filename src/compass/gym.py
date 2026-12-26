"""A school gymnasium for the film. Only looks: nothing here touches anything.

The T is an exercise mat, the goal is tape on the floorboards, and the dog's belt is a hula hoop.
Adding these shapes leaves the joints as they are, so recorded takes replay unchanged.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np

from compass.dog import BELT_RADIUS
from compass.env_ops import DEFAULT_GOAL, Pose
from compass.geometry import t_outline
from compass.yard import T_BOXES, describe, to_metres

# Paul Tol's "bright" scheme, which stays apart for colour-blind viewers.
MAT, TAPE, HOOP, HAND = "#4477AA", "#228833", "#EE6677", "#EE6677"
TAPE_HALF_WIDTH = 0.045
HOOP_THICKNESS = 0.018
FLOOR_TILE_M = 8.0
FLOORBOARDS = Path("artifacts/floorboards.png")


def model(goal: Pose = DEFAULT_GOAL, width: int = 1920, height: int = 1080) -> mujoco.MjModel:
    spec = describe(goal)
    _floor(spec)
    _tape(spec, goal)
    _hoop(spec)
    for index in range(len(T_BOXES)):
        spec.geom(f"load_{index}").rgba = _rgba(MAT)
        spec.delete(spec.geom(f"goal_{index}"))
    spec.worldbody.lights[0].castshadow = False
    spec.worldbody.lights[0].diffuse = [0.0, 0.0, 0.0]
    spec.worldbody.lights[0].specular = [0.0, 0.0, 0.0]
    spec.worldbody.add_light(
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[0, 0, 8],
        dir=[0.35, 0.45, -1.0],
        diffuse=[0.55, 0.53, 0.5],
        specular=[0.05, 0.05, 0.05],
        castshadow=True,
    )
    built = spec.compile()
    built.vis.headlight.ambient[:] = 0.42
    built.vis.headlight.diffuse[:] = 0.18
    built.vis.headlight.specular[:] = 0.0
    built.vis.global_.offwidth, built.vis.global_.offheight = width, height
    built.vis.quality.shadowsize = 8192
    built.vis.quality.offsamples = 8
    built.stat.extent = 8.0
    return built


def add_hand(scene: mujoco.MjvScene, model, data, shove: np.ndarray) -> None:
    """An arrow for the push, on the dog's back, pointing the way it is pushed."""
    size = float(np.linalg.norm(shove))
    if size < 1e-6 or scene.ngeom >= scene.maxgeom:
        return
    aim = np.array([shove[0] / size, shove[1] / size, 0.0])
    tip = data.xpos[model.body("a_trunk").id] + np.array([0, 0, 0.1]) - 0.12 * aim
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
        np.array(_rgba(HAND), dtype=np.float32),
    )  # fmt: skip
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.07, tip - 0.9 * aim, tip)
    scene.ngeom += 1


def _floor(spec: mujoco.MjSpec) -> None:
    FLOORBOARDS.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(FLOORBOARDS), _floorboards())
    spec.add_texture(
        name="boards", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(FLOORBOARDS.resolve())
    )
    material = spec.add_material(name="boards", reflectance=0.06, specular=0.1, shininess=0.3)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "boards"
    material.texuniform = True
    material.texrepeat = [1 / FLOOR_TILE_M, 1 / FLOOR_TILE_M]
    floor = spec.geom("floor")
    floor.material = "boards"
    floor.rgba = [1, 1, 1, 1]


def _floorboards(size: int = 4096) -> np.ndarray:
    """Long narrow boards with their ends staggered, in the colours of varnished maple."""
    rng = np.random.default_rng(7)
    rows = 96
    height = size // rows
    image = np.zeros((height * rows, size, 3), dtype=np.float32)
    grain = cv2.GaussianBlur(
        rng.normal(0, 1, image.shape[:2]).astype(np.float32), (0, 0), 28, sigmaY=0.8
    )
    grain /= grain.std()
    for row in range(rows):
        top, edges = row * height, np.sort(rng.integers(0, size, 3))
        for start, end in zip([0, *edges], [*edges, size], strict=True):
            tone = np.array([126, 178, 214]) * rng.uniform(0.93, 1.05)  # BGR
            image[top : top + height, start:end] = tone
            image[top : top + height, max(end - 1, 0) : end] *= 0.72
        image[top : top + 1] *= 0.78
    return np.clip(image * (1 + 0.025 * grain[..., None]), 0, 255).astype(np.uint8)


def _tape(spec: mujoco.MjSpec, goal: Pose) -> None:
    corners = to_metres(t_outline(goal))
    for index, (start, end) in enumerate(itertools.pairwise(corners)):
        middle, along = (start + end) / 2, end - start
        length, turn = float(np.hypot(*along)), math.atan2(along[1], along[0])
        spec.worldbody.add_geom(
            name=f"tape_{index}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[middle[0], middle[1], 0.002],
            quat=[math.cos(turn / 2), 0, 0, math.sin(turn / 2)],
            size=[length / 2 + TAPE_HALF_WIDTH, TAPE_HALF_WIDTH, 0.002],
            contype=0,
            conaffinity=0,
            rgba=_rgba(TAPE),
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
