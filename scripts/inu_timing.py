"""Does it matter when the stalled dog is pushed?

The policy plans eight steps at a time and looks at the world only when a plan runs out: every 4 s
of the dog's time. Here the dog keeps following the plan it has, and is pushed for 1 s at 60 N so
that the push ends 0, 1, 2 or 3 s before the next look. Every arm of a stall draws the same noise.

Usage:
  uv run python scripts/inu_timing.py run 0 10 --device mps     (share 0 of 10)
  uv run python scripts/inu_timing.py judge
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from inu_nudge import DIRECTIONS, PREDICTED, PUSH_STEPS, aim, load_stalls

from compass.agent import CompassAgent, PolicyAgent
from compass.env_ops import DEFAULT_GOAL
from compass.policy_loader import load_pretrained
from compass.stall import CARRIED
from compass.yard import Yard, build

OUTPUT = Path("results/oyo2/inu/timing")
GAPS = (0, 1, 2, 3)  # seconds from the end of the push to the next look
LOOK = 8  # policy steps between looks
FOLLOW_STEPS = 240  # 120 s, counted from the next look
STEPS_PER_SECOND = 2
ARMS = ((None, "none"), *((gap, direction) for gap in GAPS for direction in DIRECTIONS))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["run", "judge"])
    parser.add_argument("share", type=int, nargs="?", default=0)
    parser.add_argument("shares", type=int, nargs="?", default=1)
    parser.add_argument("--device", default="mps", choices=["cpu", "mps"])
    args = parser.parse_args()
    if args.part == "judge":
        judge()
        return
    started = time.perf_counter()
    stalls = sorted(load_stalls().items())[args.share :: args.shares]
    branches = run(load_pretrained(device=args.device), stalls)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / f"branches_{args.share}.json").write_text(
        json.dumps(branches) + "\n", encoding="utf-8"
    )
    print(f"part {args.share}: {len(stalls)} stalls, {time.perf_counter() - started:.0f}s")


def run(loaded, stalls, follow: int = FOLLOW_STEPS) -> list[dict]:
    model = build()
    branches = [
        {"seed": seed, "gap": gap, "direction": direction}
        for seed, _ in stalls
        for gap, direction in ARMS
    ]
    saved, yards = dict(stalls), []
    for branch in branches:
        yard = Yard(model, np.array([60.0, 60.0]), (400.0, 400.0, 0.0))
        yard.restore(saved[branch["seed"]])
        yards.append(yard)
    noise = [branch["seed"] * 10 for branch in branches]
    agent = CompassAgent(PolicyAgent(loaded, noise), [DEFAULT_GOAL] * len(yards))
    agent.reset()
    before = [_row(yard) for yard in yards]
    best = np.zeros(len(yards))
    for step in range(LOOK + follow):
        for yard, branch in zip(yards, branches, strict=True):
            begins = _begins(branch["gap"])
            if step == begins:
                yard.shove = PREDICTED * aim(yard, branch["seed"], 0, branch["direction"])
            elif begins is not None and step == begins + PUSH_STEPS:
                yard.shove = np.zeros(2)
        if step == LOOK:
            for yard, branch, start in zip(yards, branches, before, strict=True):
                now = _row(yard)
                branch["dog_off_at_look_px"] = float(np.hypot(*(now[3:5] - start[3:5])))
                branch["t_off_at_look_px"] = float(np.hypot(*(now[:2] - start[:2])))
                branch["t_turn_at_look_deg"] = float(abs(np.degrees(now[2] - start[2])))
                branch["coverage_at_look"] = yard.coverage(DEFAULT_GOAL)
        seen = [yard.observe() for yard in yards]
        actions = agent.act(np.stack([s[0] for s in seen]), np.stack([s[1] for s in seen]))
        for index, (yard, action) in enumerate(zip(yards, actions, strict=True)):
            yard.step(action)
            if step >= LOOK:
                best[index] = max(best[index], yard.coverage(DEFAULT_GOAL))
    for branch, yard, top in zip(branches, yards, best, strict=True):
        branch["coverage_best"], branch["fell"] = float(top), yard.fell
    return branches


def judge() -> None:
    files = sorted(OUTPUT.glob("branches_*.json"))
    branches = [branch for file in files for branch in json.loads(file.read_text(encoding="utf-8"))]
    seeds = sorted({branch["seed"] for branch in branches})
    picks = np.random.default_rng(0).integers(len(seeds), size=(5000, len(seeds)))
    untouched = _carried(branches, seeds, None)
    table, effects = {}, {}
    for gap in GAPS:
        effects[gap] = _carried(branches, seeds, gap) - untouched
        pushed = [b for b in branches if b["gap"] == gap]
        table[str(gap)] = {
            "carried": float(_carried(branches, seeds, gap).mean()),
            "effect": float(effects[gap].mean()),
            "effect_95": [
                float(v) for v in np.percentile(effects[gap][picks].mean(axis=1), [2.5, 97.5])
            ],
            "by_direction": {
                d: float(_carried(branches, seeds, gap, d).mean()) for d in DIRECTIONS
            },
            "median_dog_off_at_look_px": float(
                np.median([b["dog_off_at_look_px"] for b in pushed])
            ),
            "median_t_off_at_look_px": {
                d: float(np.median([b["t_off_at_look_px"] for b in pushed if b["direction"] == d]))
                for d in DIRECTIONS
            },
            "falls": sum(b["fell"] for b in pushed),
            "branches": len(pushed),
        }
    works = table["0"]["effect_95"][0] > 0
    fades = effects[3].mean() < effects[0].mean() / 2
    report = {
        "stalls": len(seeds),
        "untouched_carried": float(untouched.mean()),
        "table": table,
        "pushing right before the look works": bool(works),
        "three seconds earlier, less than half is left": bool(fades),
        "prediction": "HIT" if works and fades else "MISS",
    }
    (OUTPUT / "judgement.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


def _carried(branches, seeds, gap, direction: str | None = None) -> np.ndarray:
    """For each stall, the share of its branches at `gap` that carried the T within the 120 s."""
    chosen = [b for b in branches if b["gap"] == gap and direction in (None, b["direction"])]
    return np.array(
        [np.mean([b["coverage_best"] >= CARRIED for b in chosen if b["seed"] == s]) for s in seeds]
    )


def _begins(gap: int | None) -> int | None:
    return None if gap is None else LOOK - PUSH_STEPS - gap * STEPS_PER_SECOND


def _row(yard: Yard) -> np.ndarray:
    return np.array([*yard.t_pose(), *yard.hand_px()])


if __name__ == "__main__":
    main()
