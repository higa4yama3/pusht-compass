"""Gate D2: does the desk-top policy, unchanged, carry a big T when a dog is its hand?

Same starts as the desk-top baseline (seeds 1000-1019), blown up to the dog's size.

Usage: uv run python scripts/inu_carry.py --device mps            (gate D2)
       uv run python scripts/inu_carry.py --moved --device mps    (gate D3: the compass's goal)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from compass.agent import CompassAgent, PolicyAgent
from compass.design import MOVED_GOAL
from compass.env_ops import DEFAULT_GOAL, block_pose, make_env
from compass.metrics import wilson_interval
from compass.policy_loader import load_pretrained
from compass.yard import SLOWDOWN, Yard, build

OUTPUT = Path("results/oyo2/inu/carry.json")
SEEDS = tuple(range(1000, 1020))
STEPS = 300
CARRIED, NEEDED, FALLS_ALLOWED = 0.90, 10, 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps", choices=["cpu", "mps"])
    parser.add_argument("--moved", action="store_true", help="use the goal application 1 moved to")
    args = parser.parse_args()
    goal = MOVED_GOAL if args.moved else DEFAULT_GOAL
    output = OUTPUT.with_name("carry_moved.json") if args.moved else OUTPUT
    started = time.perf_counter()
    model = build(goal)
    yards = [_yard(model, seed) for seed in SEEDS]
    agent = CompassAgent(
        PolicyAgent(load_pretrained(device=args.device), SEEDS), [goal] * len(yards)
    )
    agent.reset()
    cover, paths = [[y.coverage(goal)] for y in yards], [[_state(y)] for y in yards]
    for _ in range(STEPS):
        seen = [yard.observe() for yard in yards]
        actions = agent.act(np.stack([s[0] for s in seen]), np.stack([s[1] for s in seen]))
        for index, (yard, action) in enumerate(zip(yards, actions, strict=True)):
            yard.step(action)
            cover[index].append(yard.coverage(goal))
            paths[index].append(_state(yard))
    best = np.max(cover, axis=1)
    carried, falls = int((best >= CARRIED).sum()), sum(yard.fell for yard in yards)
    checks = {"carried to 90%": carried >= NEEDED, "stays on its feet": falls <= FALLS_ALLOWED}
    report = {
        "carried_90": carried,
        "carried_95": int((best > 0.95).sum()),
        "carried_80": int((best >= 0.80).sum()),
        "trials": len(yards),
        "wilson_95_of_carried_90": wilson_interval(carried, len(yards)),
        "median_best_coverage": float(np.median(best)),
        "falls": falls,
        "dog_seconds_per_trial": STEPS * 0.1 * SLOWDOWN,
        "checks": checks,
        "gate": "PASS" if all(checks.values()) else "FAIL",
    }
    print(json.dumps(report, indent=1), f"\n{time.perf_counter() - started:.0f}s")
    trials = [
        {
            "seed": seed,
            "fell": yard.fell,
            "best": float(b),
            "coverage": np.round(c, 4).tolist(),
            "path": p,
        }
        for seed, yard, b, c, p in zip(SEEDS, yards, best, cover, paths, strict=True)
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({**report, "trials": trials}, separators=(",", ":"))
    output.write_text(text + "\n", encoding="utf-8")


def _yard(model, seed: int) -> Yard:
    env = make_env()
    try:
        observation, _ = env.reset(seed=seed)
        return Yard(model, observation["agent_pos"], block_pose(env))
    finally:
        env.close()


def _state(yard: Yard) -> list[float]:
    x, y, angle = yard.t_pose()
    values = [x, y, angle, *yard.hand_px(), yard.dog.yaw(yard.data)]
    return [round(float(value), 3) for value in values]


if __name__ == "__main__":
    main()
