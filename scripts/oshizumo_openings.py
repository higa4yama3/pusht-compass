"""Gate 1b: does the hand that leaves fewer openings win, when both push equally hard?

Each seed is played twice with the knob on either side, so a left-right bias cancels. The effect of
a knob is half the difference between the two matches, positive when the T goes the favoured way.

Usage: uv run python scripts/oshizumo_openings.py slow --device mps   (or: strong, judge)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from compass.match2d import HAND_A, HAND_B, Match, places, play, touching
from compass.metrics import spearman
from compass.policy_loader import load_pretrained

OUTPUT = Path("results/oyo2/gate1b")
SEEDS = tuple(range(301, 321))
KNOBS = {"slow": {"slowdown": 1.5}, "strong": {"strength_ratio": 3.0}}
SETTLE = 50  # samples (5 s) before the T's place starts to count
NEEDED = 15


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=[*KNOBS, "judge"])
    parser.add_argument("--device", default="mps", choices=["cpu", "mps"])
    args = parser.parse_args()
    if args.part == "judge":
        judge()
        return
    started = time.perf_counter()
    matches = [Match(seed, side, **KNOBS[args.part]) for seed in SEEDS for side in "AB"]
    paths = play(load_pretrained(device=args.device), matches)
    records = [
        {**dataclasses.asdict(match), "path": np.round(path, 3).tolist()}
        for match, path in zip(matches, paths, strict=True)
    ]
    _write(args.part, {"matches": records})
    print(f"{args.part}: {len(matches)} matches, {time.perf_counter() - started:.0f}s")


def judge() -> None:
    report = {name: _effects(name) for name in KNOBS}
    slow, strong = report["slow"], report["strong"]
    checks = {
        "the faster hand leaves fewer openings": slow["fewer_openings"] >= NEEDED,
        "the T goes the faster hand's way": slow["favoured_way"] >= NEEDED,
        "tempo x1.5 moves the T more than strength x3": slow["median_effect"]
        > strong["median_effect"],
    }
    report = {**report, "checks": checks, "gate": "PASS" if all(checks.values()) else "FAIL"}
    _write("judgement", report)
    print(json.dumps(report, indent=1))


def _effects(name: str) -> dict:
    records = json.loads((OUTPUT / f"{name}.json").read_text(encoding="utf-8"))["matches"]
    rows = {(m["seed"], m["favoured"]): _measure(np.array(m["path"])) for m in records}
    effect = np.array([(rows[s, "A"][0] - rows[s, "B"][0]) / 2 for s in SEEDS])
    # Openings are counted for A minus B, so the favoured hand's surplus is the same half difference.
    surplus = np.array([(rows[s, "A"][1] - rows[s, "B"][1]) / 2 for s in SEEDS])
    everything = np.array(list(rows.values()))
    return {
        "seeds": len(SEEDS),
        "favoured_way": int((effect > 0).sum()),
        "median_effect": float(np.median(effect)),
        "effect_quartiles": [float(v) for v in np.percentile(effect, [25, 75])],
        "fewer_openings": int((surplus < 0).sum()),
        "median_opening_surplus": float(np.median(surplus)),
        "rank_correlation_openings_place": spearman(everything[:, 1], everything[:, 0]),
    }


def _measure(path: np.ndarray) -> tuple[float, float]:
    """The T's mean place, and how much more often A was off the T while B was on it than vice versa."""
    a, b = touching(path, HAND_A), touching(path, HAND_B)
    return float(places(path)[SETTLE:].mean()), float((b & ~a).mean() - (a & ~b).mean())


def _write(name: str, report: dict) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, separators=(",", ":"), ensure_ascii=False)
    (OUTPUT / f"{name}.json").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
