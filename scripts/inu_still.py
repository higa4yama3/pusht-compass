"""Two moments of one stall, untouched on the left and pushed on the right.

Usage: uv run python scripts/inu_still.py 3274 1 20 artifacts/still.png     (seconds into the take)
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

from compass import gym

PER_SECOND = 25
WIDTH, HEIGHT = 960, 640


def main() -> None:
    seed, *moments, output = sys.argv[1:]
    take = np.load(Path("artifacts/takes") / f"nudge_{seed}.npz")
    model = gym.model(width=WIDTH, height=HEIGHT)
    data, renderer = mujoco.MjData(model), mujoco.Renderer(model, HEIGHT, WIDTH)
    camera = mujoco.MjvCamera()
    camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = (
        [-0.3, 0.85, 0.1],
        7.0,
        292,
        -36,
    )
    rows = []
    for moment in moments:
        frames = []
        for tape in take["tapes"]:
            row = tape[min(int(float(moment) * PER_SECOND), len(tape) - 1)]
            data.qpos[:] = row[: model.nq]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera)
            gym.add_hand(renderer.scene, model, data, row[model.nq :])
            frames.append(renderer.render()[:, :, ::-1].copy())
        rows.append(np.hstack(frames))
    cv2.imwrite(output, np.vstack(rows))
    print(output)


if __name__ == "__main__":
    main()
