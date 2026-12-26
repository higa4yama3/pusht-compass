"""Main experiment: how hard a push gets a dog that is standing still going again?

Every stall is played on from the same saved moment: untouched, or with one second of a hand on its
back. The policy draws the same noise in every branch, so the branches differ only by the push. The
policy looks again right after the second is over, and the T's movement counts from then on, so what
the hand itself did to the T is not counted.

Usage:
  uv run python scripts/inu_nudge.py run 0 4 --device mps     (part 0 of 4)
  uv run python scripts/inu_nudge.py judge
  uv run python scripts/inu_nudge.py follow 0 4 --device mps  (untouched and 60 N, for 120 s)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from shapely.geometry import Point
from shapely.ops import nearest_points

from compass.agent import CompassAgent, PolicyAgent
from compass.env_ops import DEFAULT_GOAL
from compass.geometry import t_polygon
from compass.policy_loader import load_pretrained
from compass.stall import RESTART_WITHIN, restarted
from compass.yard import Yard, build

STALLS = Path("results/oyo2/inu/nudge/stalls")
OUTPUT = Path("results/oyo2/inu/nudge")
FORCES = (20, 40, 60, 80)
DIRECTIONS = ("away", "toward", "side")
ARMS = ((0, "none"), *((force, direction) for force in FORCES for direction in DIRECTIONS))
DRAWS = 2  # noise streams per stall
PUSH_STEPS = 2  # 1 s
PREDICTED = 60
FOLLOW_STEPS = 240  # 120 s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["run", "judge", "follow"])
    parser.add_argument("share", type=int, nargs="?", default=0)
    parser.add_argument("shares", type=int, nargs="?", default=1)
    parser.add_argument("--device", default="mps", choices=["cpu", "mps"])
    args = parser.parse_args()
    if args.part == "judge":
        judge()
    elif args.part == "follow":
        arms = [arm for arm in ARMS if arm[0] in (0, PREDICTED)]
        run(args.share, args.shares, args.device, arms, 1, FOLLOW_STEPS, "follow")
    else:
        run(args.share, args.shares, args.device)


def run(
    share: int,
    shares: int,
    device: str,
    arms=ARMS,
    draws: int = DRAWS,
    steps: int = RESTART_WITHIN,
    name: str = "branches",
) -> None:
    started = time.perf_counter()
    stalls = sorted(load_stalls().items())[share::shares]
    model = build()
    branches = [
        {"seed": seed, "force": force, "direction": direction, "draw": draw}
        for seed, _ in stalls
        for force, direction in arms
        for draw in range(draws)
    ]
    saved = dict(stalls)
    yards = [_push(model, saved[branch["seed"]], branch) for branch in branches]
    noise = [branch["seed"] * 10 + branch["draw"] for branch in branches]
    agent = CompassAgent(
        PolicyAgent(load_pretrained(device=device), noise), [DEFAULT_GOAL] * len(yards)
    )
    agent.reset()
    paths = [[_row(yard)] for yard in yards]
    best = [yard.coverage(DEFAULT_GOAL) for yard in yards]
    for _ in range(steps):
        seen = [yard.observe() for yard in yards]
        actions = agent.act(np.stack([s[0] for s in seen]), np.stack([s[1] for s in seen]))
        for yard, action, path in zip(yards, actions, paths, strict=True):
            yard.step(action)
            path.append(_row(yard))
        best = [max(b, yard.coverage(DEFAULT_GOAL)) for b, yard in zip(best, yards, strict=True)]
    for branch, yard, path, top in zip(branches, yards, paths, best, strict=True):
        branch["restarted_after"] = None if yard.fell else restarted(np.array(path))
        branch["fell"] = yard.fell
        branch["coverage_end"], branch["coverage_best"] = yard.coverage(DEFAULT_GOAL), top
    (OUTPUT / f"{name}_{share}.json").write_text(json.dumps(branches) + "\n", encoding="utf-8")
    print(
        f"part {share}: {len(stalls)} stalls, {len(branches)} branches, {time.perf_counter() - started:.0f}s"
    )


def judge() -> None:
    files = sorted(OUTPUT.glob("branches_*.json"))
    branches = [branch for file in files for branch in json.loads(file.read_text(encoding="utf-8"))]
    seeds = sorted({branch["seed"] for branch in branches})
    share = {force: _per_stall(branches, seeds, force) for force in (0, *FORCES)}
    picks = np.random.default_rng(0).integers(len(seeds), size=(5000, len(seeds)))
    table = {
        str(force): {
            "restarted": float(values.mean()),
            "95": [float(v) for v in np.percentile(values[picks].mean(axis=1), [2.5, 97.5])],
            "stalls_better_than_untouched": int((values > share[0]).sum()),
            "stalls_worse_than_untouched": int((values < share[0]).sum()),
        }
        for force, values in share.items()
    }
    half = next((force for force in (0, *FORCES) if share[force].mean() >= 0.5), None)
    report = {
        "stalls": len(seeds),
        "table": table,
        "by_direction": {
            direction: {
                str(force): float(_per_stall(branches, seeds, force, direction).mean())
                for force in FORCES
            }
            for direction in DIRECTIONS
        },
        "falls": {
            str(force): sum(b["fell"] for b in branches if b["force"] == force)
            for force in (0, *FORCES)
        },
        "first_force_with_half_restarted": half,
        "predicted": PREDICTED,
        "prediction": "HIT" if half == PREDICTED else "MISS",
    }
    (OUTPUT / "judgement.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


def load_stalls() -> dict[int, np.ndarray]:
    return {
        int(seed): state
        for file in sorted(STALLS.glob("*.npz"))
        for seed, state in np.load(file).items()
    }


def _per_stall(branches, seeds, force: int, direction: str | None = None) -> np.ndarray:
    """For each stall, the share of its branches at `force` in which the T got going."""
    chosen = [b for b in branches if b["force"] == force and direction in (None, b["direction"])]
    return np.array(
        [
            np.mean([b["restarted_after"] is not None for b in chosen if b["seed"] == s])
            for s in seeds
        ]
    )


def _push(model, saved: np.ndarray, branch: dict, after_control=None) -> Yard:
    """Bring the stall back and hold still for a second, with or without the hand."""
    yard = Yard(model, np.array([60.0, 60.0]), (400.0, 400.0, 0.0))
    yard.restore(saved)
    home = yard.hand_px()
    yard.shove = branch["force"] * aim(yard, branch["seed"], branch["draw"], branch["direction"])
    for _ in range(PUSH_STEPS):
        yard.step(home, after_control)
    yard.shove = np.zeros(2)
    branch["pushed_px"] = float(np.linalg.norm(yard.hand_px() - home))
    return yard


def aim(yard: Yard, seed: int, draw: int, direction: str) -> np.ndarray:
    """The unit vector of a push: away from the nearest point of the T, towards it, or sideways."""
    home = yard.hand_px()
    nearest = nearest_points(t_polygon(yard.t_pose()), Point(*home))[0]
    away = home - np.array([nearest.x, nearest.y])
    away /= np.linalg.norm(away)
    left = 1 if np.random.default_rng([seed, draw]).random() < 0.5 else -1
    turn = {"none": 0.0, "away": 0.0, "toward": math.pi, "side": left * math.pi / 2}
    cosine, sine = math.cos(turn[direction]), math.sin(turn[direction])
    return np.array([cosine * away[0] - sine * away[1], sine * away[0] + cosine * away[1]])


def _row(yard: Yard) -> list[float]:
    return [float(v) for v in (*yard.t_pose(), *yard.hand_px())]


if __name__ == "__main__":
    main()
