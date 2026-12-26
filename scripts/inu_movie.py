"""The film: nine scenes, each drawn from recorded takes and measured results.

Every number on screen is read from results/, so the film cannot drift from the measurements.

Usage:
  uv run python scripts/inu_movie.py scene 5      (writes artifacts/movie/5.mp4)
  uv run python scripts/inu_movie.py join         (artifacts/movie/film.mp4)
"""

# ruff: noqa: RUF001  the captions are Japanese

from __future__ import annotations

import json
import subprocess
import sys
import unicodedata
from collections.abc import Iterator
from functools import cache
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from compass import gym
from compass.design import MOVED_GOAL
from compass.env_ops import DEFAULT_GOAL, Pose
from compass.geometry import t_outline
from compass.yard import to_metres, to_px

WIDTH, HEIGHT, FPS = 1920, 1080, 25
TAKES, MOVIE = Path("artifacts/takes"), Path("artifacts/movie")
RESULTS = Path("results/oyo2")
INK, SOFT, FAINT, PAPER = "#191919", "#666666", "#D0D0D0", "#FFFFFF"
RIVAL = "#AA3377"  # the second hand in the sumo scene, same scheme as gym.py
MARGIN = 84
FONTS = Path("/System/Library/Fonts")


def main() -> None:
    MOVIE.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "join":
        join()
        return
    number = int(sys.argv[2])
    count = _encode(MOVIE / f"{number}.mp4", _faded(list(SCENES[number]())))
    print(f"scene {number}: {count / FPS:.1f}s")


def join() -> None:
    listing = MOVIE / "scenes.txt"
    listing.write_text("".join(f"file '{number}.mp4'\n" for number in SCENES), encoding="utf-8")
    output = MOVIE / "film.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-i", str(listing), "-c", "copy",
         "-movflags", "+faststart", "-map_metadata", "-1", str(output)],
        check=True,
    )  # fmt: skip
    print(output)


def stands_still() -> Iterator[np.ndarray]:
    for frame in _replay("nudge_3274", 0, 5.0, 12.0, 1, view=STALL_VIEW):
        yield _caption(
            frame,
            "壊れていないのに、止まった。",
            "荷物を運ぶ途中の犬が、その場で足踏みを続けている",
            "等倍",
        )


def on_the_desk() -> Iterator[np.ndarray]:
    rows = np.load(TAKES / "desk_1007.npy")
    for index in range(int((len(rows) - 1) / 10 * FPS)):
        row = _between(rows, index / FPS * 10)
        frame = _desk(row[:3], [(row[3:5], gym.HOOP)], [(DEFAULT_GOAL, gym.TAPE)])
        yield _caption(
            frame, "机の上で T を押す手本から、学んだ方策がある",
            "応用1で使ったもの。赤い丸が指、緑の枠がゴール", "等倍",
        )  # fmt: skip


def dog_carries() -> Iterator[np.ndarray]:
    for frame in _replay("carry_1007", 0, 0, None, 2, foot=PIPELINE_BAND):
        yield _pipeline(
            _caption(
                frame, "同じ方策を、学習し直さずに犬へ載せる",
                "同じ初期配置。大きさの比を保って広げ、時間を5倍に延ばす。T は 2.9 m 角", "2倍速",
            )
        )  # fmt: skip


def another_goal() -> Iterator[np.ndarray]:
    result = _result("inu/carry_moved.json")
    words = (
        "応用1のコンパスを渡すと、別のゴールへも運ぶ",
        f"灰色が学習したときのゴール、緑が新しいゴール。{len(result['trials'])}回中{result['carried_90']}回で運べた",
    )
    for frame in _replay("moved_1010", 0, 0, 14, 2, goal=MOVED_GOAL):
        yield _caption(frame, *words, "2倍速")
    for frame in _replay("moved_1010", 0, 58, 96, 2, goal=MOVED_GOAL):
        yield _caption(frame, *words, "2倍速（途中を省略）")


def same_moment() -> Iterator[np.ndarray]:
    cover = np.load(TAKES / "nudge_3274.npz")["cover"]
    # The policy never stops by itself; like gym-pusht, a run is over once 95% is covered.
    home = int(np.argmax(cover[:, 1] >= 0.95))
    seconds = 1.0 + home * 0.5
    halves = [
        list(_replay("nudge_3274", side, 0, seconds, 1, view=STALL_VIEW, width=WIDTH // 2))
        for side in (0, 1)
    ]
    last = len(halves[0]) - 1
    order = [0] * int(2.5 * FPS) + list(range(FPS)) + list(range(FPS, last, 2)) + [last] * (4 * FPS)
    for place, index in enumerate(order):
        frame = np.hstack([half[index] for half in halves])
        frame[190:, WIDTH // 2 - 1 : WIDTH // 2 + 1] = 208
        done = index == last
        step = home if done else min(max(int((index / FPS - 1.0) / 0.5), 0), home)
        speed = "静止" if done or place < 2.5 * FPS else "等倍" if index < FPS else "2倍速"
        drawn = _caption(
            frame, "立ちすくんだ瞬間から、2つに分ける",
            "方策の乱数も同じ。違うのは、背中を1秒押したことだけ", speed,
        )  # fmt: skip
        image = Image.fromarray(drawn)
        pen = ImageDraw.Draw(image)
        for side, name in enumerate(("触らない", "60 N で1秒押す")):
            left = side * WIDTH // 2 + MARGIN
            pen.text((left, 960), name, INK, _font(36, True))
            note = f"ゴールとの重なり {cover[step, side]:.0%}"
            if done:
                note += "。運び切ったので終了" if side else f"。120秒待っても {cover[-1, 0]:.0%}"
            pen.text((left, 1010), note, SOFT, _font(30))
        if index < FPS:  # the second of the push
            left = WIDTH // 2 + MARGIN
            pen.rounded_rectangle((left, 232, left + 30, 262), 4, fill=gym.HAND)
            pen.text((left + 46, 247), "人の手（60 N）", INK, _font(32, True), anchor="lm")
        yield np.array(image)


def how_many_carried() -> Iterator[np.ndarray]:
    untouched, pushed, stalls = _follow()
    image, pen = _page(
        "うまくいった1回だけではない",
        f"立ちすくみ{stalls}回のすべてを、同じように分けて比べた",
    )
    pen.text((MARGIN, 300), "120秒のうちに運び切った割合", INK, _font(36, True))
    for row, (name, share, colour) in enumerate(
        (("触らない", untouched, "#9A9A9A"), ("60 N で1秒押す", pushed, gym.MAT))
    ):
        top = 400 + row * 210
        pen.text((MARGIN, top + 34), name, INK, _font(40))
        pen.rounded_rectangle((520, top, 520 + 1100 * share, top + 120), 6, fill=colour)
        pen.text((520 + 1100 * share + 28, top + 14), f"{share:.0%}", INK, _font(80, True))
    pen.text(
        (MARGIN, 930), "60 N は、T から離す、横、T へ寄せるの3方向の平均。本実験のあとに足した確認で、予想は立てていない",
        SOFT, _font(28),
    )  # fmt: skip
    yield from _hold(image, 9)


def the_prediction() -> Iterator[np.ndarray]:
    report = _result("inu/nudge/judgement.json")
    image, pen = _page(
        "予想は「60 N で、半分が動き出す」",
        "測る前に決めてコミットした。40秒以内に T が動き出した割合",
    )
    left, right, top, bottom = 230, 1720, 270, 850
    for level in (0, 25, 50, 75, 100):
        y = bottom - level / 100 * (bottom - top)
        pen.line((left, y, right, y), fill="#8A8A8A" if level == 50 else FAINT, width=2)
        pen.text((left - 24, y), f"{level}%", SOFT, _font(28), anchor="rm")
    for force, row in report["table"].items():
        x = left + 130 + int(force) / 80 * (right - left - 330)
        low, high = (bottom - value * (bottom - top) for value in row["95"])
        y = bottom - row["restarted"] * (bottom - top)
        pen.line((x, low, x, high), fill=gym.MAT, width=5)
        pen.ellipse((x - 14, y - 14, x + 14, y + 14), fill=gym.MAT, outline=PAPER, width=3)
        pen.text((x + 30, y - 32), f"{row['restarted']:.0%}", INK, _font(40, True), anchor="lm")
        name, predicted = (
            "触らない" if force == "0" else f"{force} N",
            int(force) == report["predicted"],
        )
        pen.text((x, bottom + 40), name, INK, _font(32, predicted), anchor="mm")
        if predicted:
            pen.text((x, bottom + 82), "↑ 予想", INK, _font(28, True), anchor="mm")
    pen.text((x, bottom + 40), name, INK, _font(32, int(force) == report["predicted"]), anchor="mm")
    pen.text(
        (MARGIN, 990), f"60 N で初めて半分を超えた。ただし押した勢いで動いた分も含み、それを除くと {_without_momentum():.0%} になる",
        SOFT, _font(28),
    )  # fmt: skip
    yield from _hold(image, 10)


def the_sumo() -> Iterator[np.ndarray]:
    matches = _result("gate1/duel_1_3.json")["matches"]
    match = next(m for m in matches if m["ratio"] == 3.0 and m["strong"] == "A")
    rows = np.array(match["path"])
    goals = [
        ((256.0 + side * 60.0, 256.0, DEFAULT_GOAL[2]), colour)
        for side, colour in ((1, gym.HOOP), (-1, RIVAL))
    ]
    for index in range(9 * FPS):
        row = _between(rows, index / FPS * 20)
        frame = _desk(row[:3], [(row[3:5], gym.HOOP), (row[5:7], RIVAL)], goals)
        yield _caption(
            frame, "採らなかった案：押し相撲",
            "同じ方策に、別々のゴールを渡した。赤の力を3倍にしても、決着はつかなかった", "2倍速",
        )  # fmt: skip


def the_end() -> Iterator[np.ndarray]:
    image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    pen = ImageDraw.Draw(image)
    pen.text((MARGIN, 400), "立ちすくんだ犬の背中を押す", INK, _font(84, True))
    pen.text((MARGIN, 530), "Physical AI 応用2 最終課題", SOFT, _font(36))
    pen.text(
        (MARGIN, 900), "予想、測定値、コード  github.com/higa4yama3/pusht-compass", INK, _font(32)
    )
    pen.text((MARGIN, 955), "すべて MuJoCo と gym-pusht のシミュレーション", SOFT, _font(28))
    yield from _hold(image, 5)


SCENES = dict(
    enumerate(
        (
            stands_still, on_the_desk, dog_carries, another_goal, same_moment,
            how_many_carried, the_prediction, the_sumo, the_end,
        ),
        start=1,
    )
)  # fmt: skip
PIPELINE_BAND = 200  # px kept clear at the bottom for the diagram
LEARNED = "#DCE6F2"
PIPELINE = (
    ("T を押す方策", "机の手本で学習（拡散）", True),
    ("大きさと時間の変換", "2.4 cm/px、時間は5倍", False),
    ("踏ん張り", "遅れた分だけ速度を足す", False),
    ("歩く方策", "強化学習で学習", True),
    ("犬の12の関節", "", None),
)
# lookat, distance, azimuth, elevation
STALL_VIEW = ([-0.25, 0.55, 0.1], 7.4, 292, -38)


def _replay(
    name, side, start, end, stride, goal: Pose = DEFAULT_GOAL, view=None, width=WIDTH, foot=40
):
    """Frames of a take from `start` to `end` seconds, `stride` times as fast as it happened."""
    tape = np.load(TAKES / f"{name}.npz")["tapes"][side]
    model = gym.model(goal, width, HEIGHT)
    data, renderer = mujoco.MjData(model), mujoco.Renderer(model, HEIGHT, width)
    camera = mujoco.MjvCamera()
    lookat, camera.distance, camera.azimuth, camera.elevation = view or _view(
        model, tape, foot=foot
    )
    camera.lookat[:] = lookat
    stop = len(tape) if end is None else min(int(end * FPS), len(tape))
    for row in tape[int(start * FPS) : stop : stride]:
        data.qpos[:] = row[: model.nq]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera)
        gym.add_hand(renderer.scene, model, data, row[model.nq :])
        yield renderer.render().copy()


def _view(model, tape: np.ndarray, elevation: float = 52.0, foot: int = 40):
    """The closest camera that keeps the dog and the whole T below the captions, all the way through.

    Looks from the side the desk is drawn from: right is -x and up is -y.
    """
    dog, load = (
        int(model.joint(name).qposadr[0]) for name in (model.body("a_trunk").jntadr[0], "load")
    )
    dogs = [
        tape[::5, dog : dog + 2] + shift
        for shift in ((0.5, 0.5), (-0.5, 0.5), (0.5, -0.5), (-0.5, -0.5))
    ]
    corners = []
    for row in tape[::5]:
        angle = 2 * np.arctan2(row[load + 6], row[load + 3])
        corners.append(t_outline((*to_px(row[load : load + 2]), angle)))
    spots = np.vstack([*dogs, to_metres(np.vstack(corners)), to_metres(t_outline(DEFAULT_GOAL))])
    lean = np.radians(elevation)
    middle = (spots.min(axis=0) + spots.max(axis=0)) / 2
    focal = HEIGHT / 2 / np.tan(np.radians(model.vis.global_.fovy) / 2)
    for distance in np.arange(6.0, 20.0, 0.1):
        for shift in np.arange(-3.0, 3.0, 0.1):
            across, ahead = -(spots[:, 0] - middle[0]), -(spots[:, 1] - middle[1] - shift)
            depth = distance + ahead * np.cos(lean)
            left = WIDTH / 2 + focal * across / depth
            down = HEIGHT / 2 - focal * ahead * np.sin(lean) / depth
            if (
                left.min() > MARGIN
                and left.max() < WIDTH - MARGIN
                and down.min() > 200
                and down.max() < HEIGHT - foot
            ):
                return [middle[0], middle[1] + shift, 0.0], distance, 270, -elevation
    raise ValueError("nothing fits")


def _desk(t_pose, hands, goals) -> np.ndarray:
    """gym-pusht from above, turned to match the dog's camera. Drawn double size, then shrunk."""
    scale, left, top = 3.6, 2 * (WIDTH - 1.8 * 512) / 2, 2 * 185
    image = np.full((2 * HEIGHT, 2 * WIDTH, 3), 255, np.uint8)

    def place(points) -> np.ndarray:
        points = np.atleast_2d(points)
        return np.stack([left + (512 - points[:, 0]) * scale, top + points[:, 1] * scale], axis=1)

    for goal, colour in goals:
        cv2.polylines(
            image, [place(t_outline(goal)).astype(np.int32)], True, _rgb(colour), 14, cv2.LINE_AA
        )
    cv2.fillPoly(
        image, [place(t_outline(tuple(t_pose))).astype(np.int32)], _rgb(gym.MAT), cv2.LINE_AA
    )
    for spot, colour in hands:
        center = tuple(int(v) for v in place(spot)[0])
        cv2.circle(image, center, int(15 * scale), _rgb(colour), -1, cv2.LINE_AA)
    return cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def _pipeline(frame: np.ndarray) -> np.ndarray:
    """What turns the policy's output into steps, along the bottom of the picture."""
    image = Image.fromarray(frame)
    pen = ImageDraw.Draw(image)
    width, gap, top, height = 310, 50, HEIGHT - PIPELINE_BAND + 25, 100
    for index, (name, note, learned) in enumerate(PIPELINE):
        left, middle = MARGIN + index * (width + gap), top + height / 2
        outline = gym.MAT if learned else FAINT if learned is None else INK
        pen.rounded_rectangle(
            (left, top, left + width, top + height), 8, LEARNED if learned else PAPER, outline, 2
        )
        centre = left + width / 2
        pen.text((centre, middle - 18 if note else middle), name, INK, _font(28, True), anchor="mm")
        pen.text((centre, middle + 22), note, SOFT, _font(21), anchor="mm")
        if index:
            pen.line((left - gap + 10, middle, left - 12, middle), INK, 3)
            pen.polygon([(left - 8, middle), (left - 22, middle - 9), (left - 22, middle + 9)], INK)
    note = "青は、学習済みのまま使うもの。黒い枠は、この課題で足したもの"
    pen.text((MARGIN, top + height + 14), note, SOFT, _font(24))
    return np.array(image)


def _caption(frame: np.ndarray, title: str, line: str, speed: str) -> np.ndarray:
    image = Image.fromarray(frame)
    pen = ImageDraw.Draw(image)
    pen.text((MARGIN, 56), title, INK, _font(52, True))
    pen.text((MARGIN, 130), line, SOFT, _font(30))
    pen.text((WIDTH - MARGIN, 66), speed, INK, _font(34, True), anchor="ra")
    return np.array(image)


def _page(title: str, line: str):
    image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    pen = ImageDraw.Draw(image)
    pen.text((MARGIN, 56), title, INK, _font(52, True))
    pen.text((MARGIN, 130), line, SOFT, _font(30))
    return image, pen


def _hold(image: Image.Image, seconds: float) -> Iterator[np.ndarray]:
    frame = np.array(image)
    for _ in range(int(seconds * FPS)):
        yield frame


def _faded(frames: list[np.ndarray], length: int = 7) -> Iterator[np.ndarray]:
    for index, frame in enumerate(frames):
        share = min(1.0, (index + 1) / length, (len(frames) - index) / length)
        yield (
            frame
            if share == 1.0
            else (255 - (255 - frame.astype(np.float32)) * share).astype(np.uint8)
        )


def _encode(output: Path, frames: Iterator[np.ndarray]) -> int:
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
         f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "17",
         "-pix_fmt", "yuv420p", str(output)],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    count = 0
    for frame in frames:
        encoder.stdin.write(frame.tobytes())
        count += 1
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError(f"ffmpeg failed on {output}")
    return count


def _follow() -> tuple[float, float, int]:
    files = sorted((RESULTS / "inu/nudge").glob("follow_*.json"))
    branches = [branch for file in files for branch in json.loads(file.read_text(encoding="utf-8"))]
    shares = [
        np.mean([b["coverage_best"] >= 0.9 for b in branches if b["force"] == force])
        for force in (0, 60)
    ]
    return float(shares[0]), float(shares[1]), len({branch["seed"] for branch in branches})


def _without_momentum() -> float:
    """The share that got going at 60 N, leaving out what moved within a second of the push."""
    files = sorted((RESULTS / "inu/nudge").glob("branches_*.json"))
    branches = [branch for file in files for branch in json.loads(file.read_text(encoding="utf-8"))]
    return float(np.mean([(b["restarted_after"] or 0) > 2 for b in branches if b["force"] == 60]))


def _result(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _between(rows: np.ndarray, place: float) -> np.ndarray:
    index = min(int(place), len(rows) - 2)
    share = min(place - index, 1.0)
    return rows[index] * (1 - share) + rows[index + 1] * share


def _rgb(code: str) -> tuple[int, ...]:
    return tuple(int(code[i : i + 2], 16) for i in (1, 3, 5))


@cache
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    wanted = f"ヒラギノ角ゴシック {'W6' if bold else 'W3'}.ttc"
    path = next(p for p in FONTS.iterdir() if unicodedata.normalize("NFC", p.name) == wanted)
    return ImageFont.truetype(str(path), size)


if __name__ == "__main__":
    main()
