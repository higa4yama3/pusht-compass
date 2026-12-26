"""Gate 1c: does a match get decided once one hand sees the T badly?

`blind` blurs one hand's view. `blind_strong` also gives the blurred hand three times the strength.
`alone` is the blurred hand with nobody against it, to compare with results/oyo2/gate1b/alone.json.

Usage: uv run python scripts/oshizumo_blindfold.py blind --device mps
       (or: blind_strong, alone, judge)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from compass.duel2d import Ring2D
from compass.match2d import Match, places, play
from compass.policy_loader import load_pretrained

OUTPUT = Path("results/oyo2/gate1c")
CLEAR_ALONE = Path("results/oyo2/gate1b/alone.json")
CLEAR_ALONE_SEEDS = tuple(range(301, 321))
SEEDS = tuple(range(401, 421))
BLUR = 20.0
KNOBS = {"blind": {"blur": BLUR}, "blind_strong": {"blur": BLUR, "strength_ratio": 1 / 3}}
SETTLE = 50
NEEDED = 15
NEEDED_EFFECT = 30.0
NEEDED_ALONE = 30


@dataclass(frozen=True)
class BlindAlone(Match):
    """The match of the same seed with only one hand, and that one blurred. `favoured` stays."""

    def ring(self) -> Ring2D:
        ring = super().ring()
        hand = ring.hands["AB".index(self.favoured)]
        return Ring2D([dataclasses.replace(hand, blur=BLUR)], ring.t_pose())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=[*KNOBS, "alone", "judge"])
    parser.add_argument("--device", default="mps", choices=["cpu", "mps"])
    args = parser.parse_args()
    if args.part == "judge":
        judge()
        return
    started = time.perf_counter()
    if args.part == "alone":
        matches = [BlindAlone(seed, side) for seed in CLEAR_ALONE_SEEDS for side in "AB"]
    else:
        matches = [Match(seed, side, **KNOBS[args.part]) for seed in SEEDS for side in "AB"]
    paths = play(load_pretrained(device=args.device), matches)
    records = [
        {**dataclasses.asdict(match), "path": np.round(path, 3).tolist()}
        for match, path in zip(matches, paths, strict=True)
    ]
    _write(args.part, {"matches": records})
    print(f"{args.part}: {len(matches)} matches, {time.perf_counter() - started:.0f}s")


def judge() -> None:
    blind, strong = _effects("blind"), _effects("blind_strong")
    clear = np.array(json.loads(CLEAR_ALONE.read_text(encoding="utf-8"))["places"])
    alone = np.array([_toward(record) for record in _load("alone")])
    checks = {
        "alone, the blurred hand does worse": int((alone < clear).sum()) >= NEEDED_ALONE,
        "the T goes the clear-eyed way": blind["clear_way"] >= NEEDED,
        "far enough to see": blind["median_effect"] >= NEEDED_EFFECT,
    }
    report = {
        "alone": {
            "worse_than_clear": int((alone < clear).sum()),
            "trials": len(alone),
            "median_place_blurred": float(np.median(alone)),
            "median_place_clear": float(np.median(clear)),
        },
        "blind": blind,
        "blind_strong": strong,
        "checks": checks,
        "gate": "PASS" if all(checks.values()) else "FAIL",
        "clear eyes beat three times the strength": strong["clear_way"] >= NEEDED,
    }
    _write("judgement", report)
    print(json.dumps(report, indent=1))


def _effects(name: str) -> dict:
    rows = {(r["seed"], r["favoured"]): _toward(r) for r in _load(name)}
    effect = np.array([(rows[seed, "A"] + rows[seed, "B"]) / 2 for seed in SEEDS])
    picks = np.random.default_rng(0).choice(effect, size=(5000, len(effect)))
    return {
        "seeds": len(effect),
        "clear_way": int((effect > 0).sum()),
        "median_effect": float(np.median(effect)),
        "median_effect_95": [
            float(v) for v in np.percentile(np.median(picks, axis=1), [2.5, 97.5])
        ],
        "effects": effect.tolist(),
    }


def _toward(record: dict) -> float:
    """The T's mean place after the start, positive on the side of `favoured`."""
    mean = float(places(np.array(record["path"]))[SETTLE:].mean())
    return mean if record["favoured"] == "A" else -mean


def _load(name: str) -> list[dict]:
    return json.loads((OUTPUT / f"{name}.json").read_text(encoding="utf-8"))["matches"]


def _write(name: str, report: dict) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, separators=(",", ":"), ensure_ascii=False)
    (OUTPUT / f"{name}.json").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
