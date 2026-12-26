"""Collect moments where the dog stands still, and see how often waiting is enough.

Exploration: this finds the stalls that the pushing experiment starts from. Every run is played to
the end, so what follows each stall shows what happens when nobody touches the dog.

Starts that put the dog inside the T are skipped: gym-pusht's hand shoves its way out, but the dog
falls through the floor, and a fallen dog looks like one standing still. The first batch (seeds
2001-2100) was collected before this was known; `summary` sets those runs aside.

Usage: uv run python scripts/inu_stalls.py 2001 2025 --device mps
       uv run python scripts/inu_stalls.py summary
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from shapely.geometry import Point

from compass.agent import CompassAgent, PolicyAgent
from compass.env_ops import AGENT_RADIUS, DEFAULT_GOAL, block_pose, make_env
from compass.geometry import t_polygon
from compass.policy_loader import load_pretrained
from compass.stall import CARRIED, RESTART_WITHIN, restarted, stalled
from compass.yard import Yard, build

OUTPUT = Path("results/oyo2/inu/stalls")
STEPS = 300
LOOK = 8  # the policy looks every 8 steps; stalls are caught just before a look


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first")
    parser.add_argument("last", type=int, nargs="?")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="mps", choices=["cpu", "mps"])
    args = parser.parse_args()
    if args.first == "summary":
        summarize()
        return
    started = time.perf_counter()
    seeds = tuple(s for s in range(int(args.first), args.last + 1) if start_gap_px(s) >= 0)
    model = build()
    yards = [_yard(model, seed) for seed in seeds]
    agent = CompassAgent(
        PolicyAgent(load_pretrained(device=args.device), seeds), [DEFAULT_GOAL] * len(seeds)
    )
    agent.reset()
    paths, cover = [[_row(y)] for y in yards], [[y.coverage(DEFAULT_GOAL)] for y in yards]
    caught: dict[int, tuple[int, np.ndarray]] = {}
    for step in range(STEPS):
        if step % LOOK == 0 and step <= STEPS - RESTART_WITHIN:
            for index, yard in enumerate(yards):
                if yard.fell or index in caught:
                    continue
                if stalled(np.array(paths[index]), np.array(cover[index])):
                    caught[index] = (step, yard.save())
        seen = [yard.observe() for yard in yards]
        actions = agent.act(np.stack([s[0] for s in seen]), np.stack([s[1] for s in seen]))
        for index, (yard, action) in enumerate(zip(yards, actions, strict=True)):
            yard.step(action)
            paths[index].append(_row(yard))
            cover[index].append(yard.coverage(DEFAULT_GOAL))
    records = []
    for index, seed in enumerate(seeds):
        record = {"seed": seed, "best": float(np.max(cover[index])), "fell": yards[index].fell}
        if index in caught:
            step, _ = caught[index]
            after = np.array(paths[index][step : step + RESTART_WITHIN + 1])
            record |= {
                "stalled_at": step,
                "coverage_then": cover[index][step],
                "pose_then": paths[index][step],
                "restarted_after": restarted(after),
                "best_after": float(np.max(cover[index][step:])),
            }
        records.append(record)
    args.output.mkdir(parents=True, exist_ok=True)
    name = f"{args.first}_{args.last}"
    (args.output / f"{name}.json").write_text(json.dumps(records) + "\n", encoding="utf-8")
    np.savez_compressed(
        args.output / f"{name}.npz", **{str(seeds[i]): s for i, (_, s) in caught.items()}
    )
    print(
        f"{name}: {len(caught)} stalls in {len(seeds)} runs, {time.perf_counter() - started:.0f}s"
    )


def summarize() -> None:
    """Pool the batches, leaving out runs that began with the dog inside the T."""
    files = sorted(OUTPUT.glob("*_*.json"))
    runs = [run for file in files for run in json.loads(file.read_text(encoding="utf-8"))]
    inside = [run for run in runs if start_gap_px(run["seed"]) < 0]
    clear = [run for run in runs if start_gap_px(run["seed"]) >= 0]
    stalls = [run for run in clear if "stalled_at" in run]
    report = {
        "runs": len(clear),
        "carried_90": sum(run["best"] >= CARRIED for run in clear),
        "falls": sum(run["fell"] for run in clear),
        "stalls": len(stalls),
        "stalls_near_goal": sum(run["coverage_then"] >= 0.85 for run in stalls),
        "restarted_by_waiting": sum(run["restarted_after"] is not None for run in stalls),
        "carried_after_waiting": sum(run["best_after"] >= CARRIED for run in stalls),
        "failures_that_stalled": sum(run["best"] < CARRIED for run in stalls),
        "set_aside_dog_inside_t": {
            "runs": len(inside),
            "falls": sum(run["fell"] for run in inside),
            "seeds": [run["seed"] for run in inside],
        },
        "stall_seeds": [run["seed"] for run in stalls],
    }
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


def start_gap_px(seed: int) -> float:
    """Distance from the edge of the dog's belt to the T at the start; negative when inside it."""
    env = make_env()
    try:
        observation, _ = env.reset(seed=seed)
        return (
            float(t_polygon(block_pose(env)).distance(Point(*observation["agent_pos"])))
            - AGENT_RADIUS
        )
    finally:
        env.close()


def _yard(model, seed: int) -> Yard:
    env = make_env()
    try:
        observation, _ = env.reset(seed=seed)
        return Yard(model, observation["agent_pos"], block_pose(env))
    finally:
        env.close()


def _row(yard: Yard) -> list[float]:
    return [float(v) for v in (*yard.t_pose(), *yard.hand_px())]


if __name__ == "__main__":
    main()
