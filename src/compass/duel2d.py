"""A 2D ring where one or two hands push the same T, and the T can push back.

gym-pusht's hand is kinematic: nothing it touches can move it. Here each hand is a body with mass,
driven by gym-pusht's own PD law. Mass, damping and stiffness are scaled together, so every hand
moves exactly alike in free space and only differs in how hard it pushes: `strength` is the
stiffness, and the force on a blocked hand is `strength * (target - position)`.

Units are pixels, kilograms and seconds. Reading 1 px as 1 mm, a strength of 800 is 800 N/m and
a friction of 2000 is 2 N.

`tempo` slows a hand's whole life down: at 0.5 it moves along the same paths in twice the time. The
force it holds against something blocking it stays the same, so tempo and strength are separate
knobs.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pymunk
from gym_pusht.envs.pusht import PushTEnv

from compass.env_ops import AGENT_RADIUS, DEFAULT_GOAL, Pose, coverage_against

K_P, K_V = 100.0, 20.0  # gym-pusht's PD gains, for a hand of unit mass
DT = 0.01
SUBSTEPS = 10
DEFAULT_STRENGTH = 800.0
T_FRICTION = 2000.0
# Mean distance from the T's centre of gravity to its area: turns friction force into torque.
T_FRICTION_ARM = 40.0


@dataclass(frozen=True)
class Hand:
    start: tuple[float, float]
    goal: Pose = DEFAULT_GOAL
    strength: float = DEFAULT_STRENGTH
    tempo: float = 1.0
    blur: float = 0.0  # px of noise on every corner of the T this hand sees


class Ring2D:
    def __init__(self, hands: Sequence[Hand], t_pose: Pose, friction: float = T_FRICTION) -> None:
        self.hands = tuple(hands)
        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)
        walls = [
            ((5, 506), (5, 5)),
            ((5, 5), (506, 5)),
            ((506, 5), (506, 506)),
            ((5, 506), (506, 506)),
        ]
        self.space.add(*[pymunk.Segment(self.space.static_body, a, b, 2) for a, b in walls])
        self.bodies = [self._add_hand(hand) for hand in hands]
        self.block, self._shapes = PushTEnv.add_tee(self.space, (0.0, 0.0), 0.0)
        # Setting the angle turns the T about its centre of gravity and moves its origin, so the
        # angle goes first and `t_pose` is where the origin really ends up.
        self.block.angle = t_pose[2]
        self.block.position = (t_pose[0], t_pose[1])
        self.space.reindex_shapes_for_body(self.block)
        self._add_friction(friction)

    @property
    def unwrapped(self) -> Ring2D:
        return self

    @staticmethod
    def get_goal_pose_body(pose: np.ndarray) -> pymunk.Body:
        return PushTEnv.get_goal_pose_body(pose)

    def step(self, targets: np.ndarray, ticks: int = SUBSTEPS) -> None:
        """Advance `ticks` hundredths of a second with every hand heading for its target."""
        for _ in range(ticks):
            for body, hand, target in zip(self.bodies, self.hands, targets, strict=True):
                offset = pymunk.Vec2d(float(target[0]), float(target[1])) - body.position
                pull = K_P * hand.tempo**2 * offset - K_V * hand.tempo * body.velocity
                body.velocity += pull * DT
            self.space.step(DT)

    def observe(self) -> tuple[np.ndarray, np.ndarray]:
        """What each hand sees: its own position and the T. Nobody sees the other hand."""
        positions = np.array([[body.position.x, body.position.y] for body in self.bodies])
        keypoints = PushTEnv.get_keypoints(self._shapes).flatten()
        return positions, np.tile(keypoints, (len(self.bodies), 1))

    def t_pose(self) -> Pose:
        x, y = self.block.position
        return (float(x), float(y), float(self.block.angle))

    def t_center(self) -> tuple[float, float]:
        x, y = self.block.local_to_world(self.block.center_of_gravity)
        return (float(x), float(y))

    def coverage(self, goal: Pose) -> float:
        return coverage_against(self, goal)

    def _add_hand(self, hand: Hand) -> pymunk.Body:
        body = pymunk.Body(hand.strength / (K_P * hand.tempo**2), math.inf)
        body.position = hand.start
        self.space.add(body, pymunk.Circle(body, AGENT_RADIUS))
        return body

    def _add_friction(self, friction: float) -> None:
        static, center = self.space.static_body, self.block.center_of_gravity
        slide = pymunk.PivotJoint(static, self.block, (0.0, 0.0), center)
        slide.max_bias, slide.max_force = 0.0, friction
        turn = pymunk.GearJoint(static, self.block, 0.0, 1.0)
        turn.max_bias, turn.max_force = 0.0, friction * T_FRICTION_ARM
        self.space.add(slide, turn)
