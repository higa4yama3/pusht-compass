"""Play 2D matches in which each hand runs the policy at its own tempo, and measure them."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from compass.agent import CompassAgent, PolicyAgent
from compass.duel2d import DEFAULT_STRENGTH, DT, SUBSTEPS, Hand, Ring2D
from compass.env_ops import AGENT_RADIUS, DEFAULT_GOAL
from compass.geometry import t_outline
from compass.policy_loader import LoadedPolicy

GOAL_GAP = 120.0
HAND_START = 130.0
MIDDLE = 256.0
BLUR_STREAM = 7919  # keeps the noise on what a hand sees apart from its diffusion noise
STRIDE = 5  # ticks between checks for a new action; every hand's period is a multiple of it
TOUCH_GAP = 2.0
# Columns of a recorded path.
T_POSE, HAND_A, HAND_B = slice(0, 3), slice(3, 5), slice(5, 7)


@dataclass(frozen=True)
class Match:
    """A pushes right from the left, B pushes left from the right. `favoured` has the better knob.

    The unfavoured hand has `1 / strength_ratio` of the strength, takes `slowdown` times as long
    over everything, and sees the T through `blur` px of noise.
    """

    seed: int
    favoured: str
    strength_ratio: float = 1.0
    slowdown: float = 1.0
    blur: float = 0.0

    def ring(self) -> Ring2D:
        rng = np.random.default_rng(self.seed)
        half, angle = GOAL_GAP / 2, DEFAULT_GOAL[2]
        # A ratio below 1 makes the unfavoured hand the stronger one; the weaker always keeps 800.
        weaker = DEFAULT_STRENGTH / min(self.strength_ratio, 1.0)
        good = {"strength": weaker * self.strength_ratio, "tempo": 1.0}
        poor = {"strength": weaker, "tempo": 1.0 / self.slowdown, "blur": self.blur}
        knobs_a, knobs_b = (good, poor) if self.favoured == "A" else (poor, good)
        hands = [
            Hand((MIDDLE - HAND_START, MIDDLE), (MIDDLE + half, MIDDLE, angle), **knobs_a),
            Hand((MIDDLE + HAND_START, MIDDLE), (MIDDLE - half, MIDDLE, angle), **knobs_b),
        ]
        pose = (
            MIDDLE + rng.uniform(-5, 5),
            MIDDLE + rng.uniform(-15, 15),
            angle + rng.uniform(-0.25, 0.25),
        )
        return Ring2D(hands, pose)


def play(loaded: LoadedPolicy, matches: Sequence[Match], seconds: float = 30.0) -> np.ndarray:
    """Paths shaped (matches, samples, 7), sampled every 0.1 s: the T's pose, hand A, hand B."""
    rings = [match.ring() for match in matches]
    crews = _crews(loaded, matches, rings)
    eyes = [
        [np.random.default_rng([BLUR_STREAM, match.seed, number]) for number in range(2)]
        for match in matches
    ]
    targets = np.stack([ring.observe()[0] for ring in rings])
    paths = [[_state(ring) for ring in rings]]
    for tick in range(0, round(seconds / DT), STRIDE):
        due = [crew for crew in crews if tick % crew[0] == 0]
        if due:
            seen = [ring.observe() for ring in rings]
            for _, rows, agent in due:
                positions = np.stack([seen[ring][0][hand] for ring, hand in rows])
                keypoints = np.stack(
                    [
                        seen[ring][1][hand]
                        + eyes[ring][hand].normal(0.0, rings[ring].hands[hand].blur, size=16)
                        for ring, hand in rows
                    ]
                )
                for (ring, hand), action in zip(rows, agent.act(positions, keypoints), strict=True):
                    targets[ring, hand] = action
        for ring, target in zip(rings, targets, strict=True):
            ring.step(target, STRIDE)
        if (tick + STRIDE) % SUBSTEPS == 0:
            paths.append([_state(ring) for ring in rings])
    return np.array(paths).transpose(1, 0, 2)


def places(path: np.ndarray) -> np.ndarray:
    """Where the T is between the goals, in percent: +100 is A's goal, -100 is B's."""
    return (path[:, 0] - MIDDLE) / (GOAL_GAP / 2) * 100.0


def touching(path: np.ndarray, hand: slice) -> np.ndarray:
    return np.array([_distance(row[hand], row[T_POSE]) for row in path]) < AGENT_RADIUS + TOUCH_GAP


def _crews(loaded, matches, rings) -> list[tuple[int, list[tuple[int, int]], CompassAgent]]:
    """Hands that act at the same moments share a batch. Each batch needs its own action queue."""
    periods: dict[int, list[tuple[int, int]]] = {}
    for index, ring in enumerate(rings):
        for number, hand in enumerate(ring.hands):
            periods.setdefault(round(SUBSTEPS / hand.tempo), []).append((index, number))
    crews = []
    for period, rows in sorted(periods.items()):
        if period % STRIDE:
            raise ValueError(f"a period of {period} ticks is not a multiple of {STRIDE}")
        # Noise depends on the seed and the side, so swapping the knobs keeps each side's luck.
        noise = [2 * matches[ring].seed + number for ring, number in rows]
        own = dataclasses.replace(loaded, policy=copy.copy(loaded.policy))
        agent = CompassAgent(
            PolicyAgent(own, noise), [rings[ring].hands[number].goal for ring, number in rows]
        )
        agent.reset()
        crews.append((period, rows, agent))
    return crews


def _state(ring: Ring2D) -> list[float]:
    return [*ring.t_pose(), *(value for body in ring.bodies for value in body.position)]


def _distance(point: np.ndarray, pose: np.ndarray) -> float:
    outline = t_outline(tuple(pose))
    start, edge = outline[:-1], np.diff(outline, axis=0)
    along = np.clip(((point - start) * edge).sum(1) / (edge**2).sum(1), 0.0, 1.0)
    return float(np.linalg.norm(point - (start + along[:, None] * edge), axis=1).min())
