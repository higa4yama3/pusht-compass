"""How far does a one-second hand on its back move a dog that means to stay put?

Sets the scale for the pushing experiment. No policy and no T within reach: the dog holds its place
while a sideways, forward or backward force acts on its trunk for 1 s.

Usage: uv run python scripts/inu_shove.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from compass.yard import Yard, build

OUTPUT = Path("results/oyo2/inu/shove.json")
FORCES = (10, 20, 30, 40, 60, 80)
DIRECTIONS = 8
SETTLE, SHOVE, AFTER = 8, 2, 8  # policy steps of 0.5 s


def main() -> None:
    model = build()
    rows = []
    for force in FORCES:
        for number in range(DIRECTIONS):
            angle = 2 * math.pi * number / DIRECTIONS
            yard = Yard(model, np.array([100.0, 100.0]), (420.0, 420.0, 0.0))
            home = yard.hand_px()
            for _ in range(SETTLE):
                yard.step(home)
            before = yard.hand_px()
            yard.shove = force * np.array([math.cos(angle), math.sin(angle)])
            for _ in range(SHOVE):
                yard.step(home)
            yard.shove = np.zeros(2)
            pushed = float(np.linalg.norm(yard.hand_px() - before))
            for _ in range(AFTER):
                yard.step(home)
            left = float(np.linalg.norm(yard.hand_px() - before))
            rows.append(
                {
                    "force": force,
                    "angle": angle,
                    "moved_px": pushed,
                    "left_px": left,
                    "fell": yard.fell,
                }
            )
    OUTPUT.write_text(json.dumps(rows) + "\n", encoding="utf-8")
    print("N    moved px (min-median-max)   4 s later   falls")
    for force in FORCES:
        group = [row for row in rows if row["force"] == force]
        moved = [row["moved_px"] for row in group]
        print(
            f"{force:3d}  {min(moved):5.1f} {np.median(moved):5.1f} {max(moved):5.1f}"
            f"   {np.median([row['left_px'] for row in group]):5.1f}   {sum(r['fell'] for r in group)}/8"
        )


if __name__ == "__main__":
    main()
