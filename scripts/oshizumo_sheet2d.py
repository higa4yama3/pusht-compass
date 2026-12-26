"""Draw recorded 2D matches as a contact sheet: one row per match, time running to the right.

Usage: uv run python scripts/oshizumo_sheet2d.py results/oyo2/gate1/duel_1_3.json --rows 0 1 20 21
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from compass.env_ops import DEFAULT_GOAL
from compass.geometry import t_outline

SIZE, FRAMES = 200, 7
SCALE = SIZE / 512
INK, BLOCK = (60, 60, 60), (150, 130, 110)
A_COLOR, B_COLOR = (40, 90, 215), (190, 120, 30)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matches", type=Path)
    parser.add_argument("--rows", type=int, nargs="+", default=[0, 1, 20, 21])
    parser.add_argument("--gap", type=float, default=120.0)
    parser.add_argument("--output", type=Path, default=Path("artifacts/sheet2d.png"))
    args = parser.parse_args()
    matches = json.loads(args.matches.read_text(encoding="utf-8"))["matches"]
    rows = [_row(matches[index], args.gap) for index in args.rows]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), np.vstack(rows))
    print(args.output)


def _row(match: dict, gap: float) -> np.ndarray:
    path = match["path"]
    picks = np.linspace(0, len(path) - 1, FRAMES).astype(int)
    frames = [_frame(path[step], gap, int(step)) for step in picks]
    knobs = {key: value for key, value in match.items() if key != "path"}
    label = " ".join(
        f"{k}:{v:.3g}" if isinstance(v, float) else f"{k}:{v}" for k, v in knobs.items()
    )
    strip = np.hstack(frames)
    cv2.putText(strip, label, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.33, INK, 1, cv2.LINE_AA)
    return strip


def _frame(state: list[float], gap: float, step: int) -> np.ndarray:
    image = np.full((SIZE, SIZE, 3), 255, dtype=np.uint8)
    for side, color in ((1, A_COLOR), (-1, B_COLOR)):
        goal = (DEFAULT_GOAL[0] + side * gap / 2, DEFAULT_GOAL[1], DEFAULT_GOAL[2])
        cv2.polylines(image, [_pixels(t_outline(goal))], True, color, 1, cv2.LINE_AA)
    cv2.fillPoly(image, [_pixels(t_outline((state[0], state[1], state[2])))], BLOCK, cv2.LINE_AA)
    for index, color in ((3, A_COLOR), (5, B_COLOR)):
        center = tuple(int(value * SCALE) for value in state[index : index + 2])
        cv2.circle(image, center, round(15 * SCALE), color, -1, cv2.LINE_AA)
    cv2.putText(
        image, str(step), (4, SIZE - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.33, INK, 1, cv2.LINE_AA
    )
    cv2.rectangle(image, (0, 0), (SIZE - 1, SIZE - 1), (220, 220, 220), 1)
    return image


def _pixels(points: np.ndarray) -> np.ndarray:
    return np.round(points * SCALE).astype(np.int32)


if __name__ == "__main__":
    main()
