"""Gate 1: is a pushing match in 2D a contest, or only a stalemate?

`solo` puts one hand that can be pushed back on gym-pusht's own starts and holds it to the same
range as `check_baseline.py`. `duel` lets two hands with goals on opposite sides push one T.

Usage:
  uv run python scripts/oshizumo_check2d.py solo --device mps
  uv run python scripts/oshizumo_check2d.py duel --device mps
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from compass.agent import CompassAgent, PolicyAgent
from compass.duel2d import DEFAULT_STRENGTH, Hand, Ring2D
from compass.env_ops import DEFAULT_GOAL, Pose, block_pose, make_env
from compass.metrics import wilson_interval
from compass.policy_loader import load_pretrained

OUTPUT = Path("results/oyo2/gate1")
SOLO_SEEDS = tuple(range(1000, 1050))
SOLO_RANGE = (29, 42)
DUEL_SEEDS = tuple(range(201, 221))
RATIOS = (1.0, 1.5, 2.0, 3.0)
GOAL_GAP = 120.0
HAND_START = 130.0
STEPS = 300
TAIL = 50
STRONG_SIDE_MIN = 15
# 95% range of "the T ends on A's side" out of 20 if neither side is favoured.
EVEN_RANGE = (6, 14)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["solo", "duel"])
    parser.add_argument("--device", default="mps", choices=["cpu", "mps"])
    parser.add_argument("--ratios", type=float, nargs="+", default=[1.0, 3.0], choices=RATIOS)
    args = parser.parse_args()
    loaded = load_pretrained(device=args.device)
    started = time.perf_counter()
    report = solo(loaded) if args.part == "solo" else duel(loaded, args.ratios)
    report["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    name = args.part if args.part == "solo" else "duel_" + "_".join(f"{r:g}" for r in args.ratios)
    (OUTPUT / f"{name}.json").write_text(
        json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    print({key: value for key, value in report.items() if key not in ("episodes", "matches")})


def solo(loaded) -> dict:
    rings = [_solo_ring(seed) for seed in SOLO_SEEDS]
    agent = CompassAgent(PolicyAgent(loaded, SOLO_SEEDS), [DEFAULT_GOAL] * len(rings))
    agent.reset()
    best = np.zeros(len(rings))
    for _ in range(STEPS):
        _step(rings, agent, active=best <= 0.95)
        best = np.maximum(best, [ring.coverage(DEFAULT_GOAL) for ring in rings])
    successes = int((best > 0.95).sum())
    return {
        "successes": successes,
        "trials": len(rings),
        "wilson_95": wilson_interval(successes, len(rings)),
        "gate": "PASS" if SOLO_RANGE[0] <= successes <= SOLO_RANGE[1] else "FAIL",
        "episodes": [
            {"seed": s, "max_coverage": float(b)} for s, b in zip(SOLO_SEEDS, best, strict=True)
        ],
    }


def duel(loaded, ratios: list[float]) -> dict:
    matches = [
        {"seed": seed, "ratio": ratio, "strong": "AB"[index % 2]}
        for ratio in ratios
        for index, seed in enumerate(DUEL_SEEDS)
    ]
    rings = [_duel_ring(match) for match in matches]
    goals = [hand.goal for ring in rings for hand in ring.hands]
    noise = [seed for match in matches for seed in (2 * match["seed"], 2 * match["seed"] + 1)]
    agent = CompassAgent(PolicyAgent(loaded, noise), goals)
    agent.reset()
    paths = [[_state(ring)] for ring in rings]
    for _ in range(STEPS):
        _step(rings, agent)
        for path, ring in zip(paths, rings, strict=True):
            path.append(_state(ring))
    for match, path in zip(matches, paths, strict=True):
        places = [_place(state) for state in path]
        match["place"] = float(np.mean(places[-TAIL:]))
        match["wander"] = float(np.ptp(places[-TAIL:]))
        match["turned_deg"] = math.degrees(path[-1][2] - path[0][2])
        match["path"] = [
            [round(value, 1 if i != 2 else 3) for i, value in enumerate(s)] for s in path
        ]
    return _judge(matches, ratios)


def _judge(matches: list[dict], ratios: list[float]) -> dict:
    report: dict = {
        "median_abs_turn_deg": float(np.median([abs(m["turned_deg"]) for m in matches]))
    }
    checks = []
    for ratio in ratios:
        group = [match for match in matches if match["ratio"] == ratio]
        if ratio == 1.0:
            places = [match["place"] for match in group]
            wins = sum(value > 0 for value in places)
            checks.append(EVEN_RANGE[0] <= wins <= EVEN_RANGE[1])
        else:
            places = [m["place"] * (1 if m["strong"] == "A" else -1) for m in group]
            wins = sum(value > 0 for value in places)
            if ratio == 3.0:
                checks.append(wins >= STRONG_SIDE_MIN)
        report[f"ratio_{ratio:g}"] = {
            "on_a_side" if ratio == 1.0 else "on_strong_side": wins,
            "trials": len(places),
            "median_place": float(np.median(places)),
            "quartiles": [float(v) for v in np.percentile(places, [25, 75])],
        }
    return {**report, "gate": "PASS" if all(checks) else "FAIL", "matches": matches}


def _solo_ring(seed: int) -> Ring2D:
    env = make_env()
    try:
        observation, _ = env.reset(seed=seed)
        start, pose = tuple(map(float, observation["agent_pos"])), block_pose(env)
    finally:
        env.close()
    return Ring2D([Hand(start=start)], pose)


def _duel_ring(match: dict) -> Ring2D:
    """A stands on the left and pushes right, B the other way. Only the T's start is jittered."""
    rng = np.random.default_rng(match["seed"])
    half, angle = GOAL_GAP / 2, DEFAULT_GOAL[2]
    strong = DEFAULT_STRENGTH * match["ratio"]
    strength_a, strength_b = (
        (strong, DEFAULT_STRENGTH) if match["strong"] == "A" else (DEFAULT_STRENGTH, strong)
    )
    hands = [
        Hand((256.0 - HAND_START, 256.0), (256.0 + half, 256.0, angle), strength_a),
        Hand((256.0 + HAND_START, 256.0), (256.0 - half, 256.0, angle), strength_b),
    ]
    pose: Pose = (
        256.0 + rng.uniform(-5, 5),
        256.0 + rng.uniform(-15, 15),
        angle + rng.uniform(-0.25, 0.25),
    )
    return Ring2D(hands, pose)


def _step(rings: list[Ring2D], agent: CompassAgent, active: np.ndarray | None = None) -> None:
    seen = [ring.observe() for ring in rings]
    actions = agent.act(np.concatenate([p for p, _ in seen]), np.concatenate([k for _, k in seen]))
    row = 0
    for index, ring in enumerate(rings):
        count = len(ring.bodies)
        if active is None or active[index]:
            ring.step(actions[row : row + count])
        row += count


def _state(ring: Ring2D) -> list[float]:
    return [*ring.t_pose(), *(value for body in ring.bodies for value in body.position)]


def _place(state: list[float]) -> float:
    """Where the T is between the goals, in percent: +100 is A's goal, -100 is B's."""
    return (state[0] - 256.0) / (GOAL_GAP / 2) * 100.0


if __name__ == "__main__":
    main()
