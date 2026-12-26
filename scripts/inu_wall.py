"""Gate D1: can the dog lean on something that does not move, and how hard?

The walking policy was never trained to push. The dog walks into a fixed wall and keeps its command
for 20 s after the belt first touches it.

Usage: uv run python scripts/inu_wall.py
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from compass.dog import (
    BELT_RADIUS,
    CONTROL_STEPS,
    PUSH_BIT,
    SIM_DT,
    Dog,
    add_dog,
    push_force,
    world,
)

OUTPUT = Path("results/oyo2/inu/wall.json")
COMMANDS = (0.2, 0.36, 0.6, 0.8, 1.13)
TYPICAL, FAST = 0.36, 0.8
SEEDS = tuple(range(10))
SECONDS = 20.0
APPROACH_LIMIT = 10.0
LOAD_FRICTION = 1.5 * 9.81 * 0.3
NEEDED_FORCE = 3 * LOAD_FRICTION


def main() -> None:
    spec = world()
    add_dog(spec, "a_")
    spec.worldbody.add_geom(
        name="wall",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.1, 0, 0.4],
        size=[0.1, 5, 0.4],
        contype=PUSH_BIT,
        conaffinity=PUSH_BIT,
    )
    model = spec.compile()
    trials = [_trial(model, command, seed) for command in COMMANDS for seed in SEEDS]
    table = {str(command): _summary(trials, command) for command in COMMANDS}
    checks = {
        "typical push holds three times the load's friction": table[str(TYPICAL)]["median_force"]
        >= NEEDED_FORCE,
        "never falls at the typical push": table[str(TYPICAL)]["falls"] == 0,
        "falls at most once at the fast push": table[str(FAST)]["falls"] <= 1,
    }
    report = {
        "needed_force": NEEDED_FORCE,
        "table": table,
        "checks": checks,
        "gate": "PASS" if all(checks.values()) else "FAIL",
    }
    print(json.dumps(report, indent=1))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({**report, "trials": trials}) + "\n", encoding="utf-8")


def _trial(model: mujoco.MjModel, command: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    data, dog = mujoco.MjData(model), Dog(model, "a_")
    dog.place(data, -BELT_RADIUS - rng.uniform(0.2, 0.6), 0.0, rng.uniform(-0.3, 0.3))
    mujoco.mj_forward(model, data)
    forces, touched, fell_at = [], None, None
    period = CONTROL_STEPS * SIM_DT
    for step in range(round((APPROACH_LIMIT + SECONDS) / period)):
        turn = np.clip(-2.0 * dog.yaw(data), -1.2, 1.2)
        dog.walk(data, np.array([command, 0.0, turn]))
        for _ in range(CONTROL_STEPS):
            mujoco.mj_step(model, data)
            force = -push_force(model, data, dog.belt)[0]
            if touched is None and force > 0:
                touched = step
            if touched is not None:
                forces.append(force)
        if dog.fallen(data):
            fell_at = step * period
            break
        if touched is not None and (step - touched) * period >= SECONDS:
            break
    steady = forces[round(2.0 / SIM_DT) :]  # skip the bump of arriving
    return {
        "command": command,
        "seed": seed,
        "touched": touched is not None,
        "fell_after": None if fell_at is None else fell_at - (touched or 0) * period,
        "mean_force": float(np.mean(steady)) if steady else None,
        "peak_force": float(np.max(forces)) if forces else None,
        "touching": float(np.mean(np.array(steady) > 0)) if steady else None,
        "yaw_at_end": dog.yaw(data),
    }


def _summary(trials: list[dict], command: float) -> dict:
    group = [trial for trial in trials if trial["command"] == command]
    held = [trial["mean_force"] for trial in group if trial["mean_force"] is not None]
    return {
        "trials": len(group),
        "touched": sum(trial["touched"] for trial in group),
        "falls": sum(trial["fell_after"] is not None for trial in group),
        "median_force": float(np.median(held)) if held else 0.0,
        "force_range": [float(min(held)), float(max(held))] if held else None,
        "median_touching": float(
            np.median([t["touching"] for t in group if t["touching"] is not None])
        ),
    }


if __name__ == "__main__":
    main()
