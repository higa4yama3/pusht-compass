"""Film one dog carrying the T from one of gate D2's starts, about 8 times faster than real time.

Usage: uv run python scripts/inu_film.py 1006 --device mps
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import mujoco

from compass.agent import CompassAgent, PolicyAgent
from compass.env_ops import DEFAULT_GOAL, block_pose, make_env
from compass.policy_loader import load_pretrained
from compass.yard import Yard, build

WIDTH, HEIGHT, FPS = 960, 540, 30
EVERY = 13  # control steps of 0.02 s per frame: 7.8 times real time
STEPS = 300
HOLD = 12


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("--device", default="mps", choices=["cpu", "mps"])
    args = parser.parse_args()
    model = build()
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
    model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = 0.45, 0.35
    model.geom_rgba[model.geom("a_belt").id][3] = 0.35  # see the dog through its belt
    env = make_env()
    observation, _ = env.reset(seed=args.seed)
    yard = Yard(model, observation["agent_pos"], block_pose(env))
    env.close()
    agent = CompassAgent(
        PolicyAgent(load_pretrained(device=args.device), [args.seed]), [DEFAULT_GOAL]
    )
    agent.reset()

    output = Path(f"artifacts/inu_{args.seed}.mp4")
    camera = mujoco.MjvCamera()
    camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = [0, 0, 0], 11.0, 90, -52
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
         f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         str(output)],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    ticks, deepest = 0, 0.0

    def film(current: Yard) -> None:
        nonlocal ticks, deepest
        belt = current.dog.belt
        for index in range(current.data.ncon):
            contact = current.data.contact[index]
            if belt in (contact.geom1, contact.geom2):
                deepest = min(deepest, contact.dist)
        if ticks % EVERY == 0:
            renderer.update_scene(current.data, camera)
            encoder.stdin.write(renderer.render().tobytes())
        ticks += 1

    best, held = 0.0, 0
    for _ in range(STEPS):
        hand, keypoints = yard.observe()
        yard.step(agent.act(hand[None], keypoints[None])[0], film)
        best = max(best, yard.coverage(DEFAULT_GOAL))
        held = held + 1 if best > 0.95 else 0
        if held >= HOLD:
            break
    encoder.stdin.close()
    encoder.wait()
    print(
        f"{output} best coverage {best:.3f}, {ticks * 0.02:.0f} s of dog time, "
        f"deepest belt overlap {-deepest * 1000:.1f} mm, fell {yard.fell}"
    )


if __name__ == "__main__":
    main()
