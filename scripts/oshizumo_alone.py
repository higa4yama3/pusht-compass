"""Post-hoc control for gate 1b, not in predictions/oyo2.md: the same starts with one hand only.

Usage: uv run python scripts/oshizumo_alone.py --device mps
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from compass.duel2d import Ring2D
from compass.match2d import Match, places, play
from compass.policy_loader import load_pretrained

SEEDS = tuple(range(301, 321))
SETTLE = 50


@dataclass(frozen=True)
class Alone(Match):
    """The match of the same seed with the other hand taken away. `favoured` is who stays."""

    def ring(self) -> Ring2D:
        ring = super().ring()
        hand = ring.hands["AB".index(self.favoured)]
        return Ring2D([hand], ring.t_pose())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps", choices=["cpu", "mps"])
    args = parser.parse_args()
    matches = [Alone(seed, side) for seed in SEEDS for side in "AB"]
    paths = play(load_pretrained(device=args.device), matches)
    toward = [
        float(places(path)[SETTLE:].mean()) * (1 if match.favoured == "A" else -1)
        for match, path in zip(matches, paths, strict=True)
    ]
    report = {
        "own_way": sum(value > 0 for value in toward),
        "trials": len(toward),
        "median_place_toward_own_goal": float(np.median(toward)),
        "places": toward,
    }
    output = Path("results/oyo2/gate1b/alone.json")
    output.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8")
    print({key: value for key, value in report.items() if key != "places"})


if __name__ == "__main__":
    main()
