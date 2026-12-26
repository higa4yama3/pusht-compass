"""Record takes for the film: every joint, 25 times a second, so rendering is a pure replay.

`nudge` plays the same stall twice side by side, untouched and pushed towards the T at 60 N, with
the same noise. `carry` plays one of the gates' starts. Takes go to artifacts/takes (not in git).

Usage:
  uv run python scripts/inu_takes.py nudge 0 8 --device mps         (share 0 of 8 of all stalls)
  uv run python scripts/inu_takes.py carry 1007 --device mps        (add --moved for the compass)
  uv run python scripts/inu_takes.py desk 1007 --device mps         (gym-pusht itself, same start)
  uv run python scripts/inu_takes.py list
"""

from __future__ import annotations

import argparse
from pathlib import Path

import inu_nudge
import numpy as np
from inu_carry import _yard

from compass.agent import CompassAgent, PolicyAgent
from compass.design import MOVED_GOAL
from compass.env_ops import DEFAULT_GOAL, block_pose, coverage, make_env
from compass.policy_loader import load_pretrained
from compass.yard import build

TAKES = Path("artifacts/takes")
KEEP_EVERY = 2  # control steps of 0.02 s
NUDGE_STEPS, CARRY_STEPS = 240, 240
STOP_AFTER = 12  # policy steps to keep rolling once the T is home


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["nudge", "carry", "desk", "list"])
    parser.add_argument("numbers", type=int, nargs="*")
    parser.add_argument("--moved", action="store_true")
    parser.add_argument("--device", default="mps", choices=["cpu", "mps"])
    args = parser.parse_args()
    if args.kind == "list":
        show()
        return
    TAKES.mkdir(parents=True, exist_ok=True)
    loaded = load_pretrained(device=args.device)
    if args.kind == "nudge":
        share, shares = args.numbers
        for seed, saved in sorted(inu_nudge.load_stalls().items())[share::shares]:
            _nudge(loaded, seed, saved)
    elif args.kind == "desk":
        for seed in args.numbers:
            _desk(loaded, seed)
    else:
        for seed in args.numbers:
            _carry(loaded, seed, args.moved)


def _nudge(loaded, seed: int, saved: np.ndarray) -> None:
    model = build()
    yards, tapes = [], []
    for force, direction in ((0, "none"), (inu_nudge.PREDICTED, "toward")):
        tape: list[np.ndarray] = []
        branch = {"seed": seed, "force": force, "direction": direction, "draw": 0}
        yards.append(inu_nudge._push(model, saved, branch, _recorder(tape)))
        tapes.append(tape)
    cover = _roll(loaded, yards, tapes, [seed * 10] * 2, DEFAULT_GOAL, NUDGE_STEPS)
    _save(f"nudge_{seed}", tapes, cover)


def _carry(loaded, seed: int, moved: bool) -> None:
    goal = MOVED_GOAL if moved else DEFAULT_GOAL
    yard, tape = _yard(build(goal), seed), []
    cover = _roll(loaded, [yard], [tape], [seed], goal, CARRY_STEPS, stop=True)
    _save(f"{'moved' if moved else 'carry'}_{seed}", [tape], cover)


def _desk(loaded, seed: int) -> None:
    env = make_env()
    observation, _ = env.reset(seed=seed)
    agent = CompassAgent(PolicyAgent(loaded, [seed]), [DEFAULT_GOAL])
    agent.reset()
    rows, home = [], 0
    for _ in range(300):
        rows.append([*block_pose(env), *observation["agent_pos"], coverage(env)])
        home += rows[-1][-1] > 0.95
        if home > 5:
            break
        action = agent.act(observation["agent_pos"][None], observation["environment_state"][None])
        observation, *_ = env.step(action[0].astype(np.float32))
    np.save(TAKES / f"desk_{seed}.npy", np.array(rows))
    print(f"desk_{seed}", len(rows) / 10, "s, best", round(max(row[-1] for row in rows), 2))


def _roll(loaded, yards, tapes, noise, goal, steps: int, stop: bool = False) -> np.ndarray:
    agent = CompassAgent(PolicyAgent(loaded, noise), [goal] * len(yards))
    agent.reset()
    recorders = [_recorder(tape) for tape in tapes]
    cover, home = [[yard.coverage(goal) for yard in yards]], 0
    for _ in range(steps):
        seen = [yard.observe() for yard in yards]
        actions = agent.act(np.stack([s[0] for s in seen]), np.stack([s[1] for s in seen]))
        for yard, action, recorder in zip(yards, actions, recorders, strict=True):
            yard.step(action, recorder)
        cover.append([yard.coverage(goal) for yard in yards])
        home += max(max(row) for row in cover) >= 0.95
        if stop and home > STOP_AFTER:
            break
    return np.array(cover)


def _recorder(tape: list[np.ndarray]):
    count = 0

    def record(yard) -> None:
        nonlocal count
        if count % KEEP_EVERY == 0:
            tape.append(np.hstack([yard.data.qpos, yard.shove]).astype(np.float32))
        count += 1

    return record


def _save(name: str, tapes, cover: np.ndarray) -> None:
    np.savez_compressed(TAKES / f"{name}.npz", tapes=np.array(tapes), cover=cover)
    print(name, "best", np.round(cover.max(axis=0), 2), flush=True)


def show() -> None:
    print("take          best coverage    seconds to 90%")
    for file in sorted(TAKES.glob("*.npz")):
        cover = np.load(file)["cover"]
        reached = [
            f"{np.argmax(column >= 0.9) * 0.5:.0f}" if (column >= 0.9).any() else "-"
            for column in cover.T
        ]
        print(f"{file.stem:14s}{np.round(cover.max(axis=0), 2)}   {reached}")


if __name__ == "__main__":
    main()
