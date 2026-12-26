"""Draw the main result as one still chart (SVG) for the report and the film.

Usage: uv run python scripts/inu_chart.py report/nudge.svg
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

JUDGEMENT = Path("results/oyo2/inu/nudge/judgement.json")
WIDTH, HEIGHT = 720, 420
LEFT, RIGHT, TOP, BOTTOM = 70, 690, 60, 350
SURFACE, INK, SOFT, GRID, SERIES = "#ffffff", "#191919", "#666666", "#e6e6e6", "#257de0"


def main() -> None:
    report = json.loads(JUDGEMENT.read_text(encoding="utf-8"))
    rows = [(int(force), row["restarted"], row["95"]) for force, row in report["table"].items()]
    marks = []
    for level in (0, 25, 50, 75, 100):
        weight = 'stroke="#9a9a9a" stroke-dasharray="5 4"' if level == 50 else f'stroke="{GRID}"'
        marks.append(f'<line x1="{LEFT}" x2="{RIGHT}" y1="{_y(level)}" y2="{_y(level)}" {weight}/>')
        marks.append(_text(LEFT - 10, _y(level) + 5, f"{level}%", SOFT, "end"))
    for force, share, (low, high) in rows:
        x, y = _x(force), _y(share * 100)
        marks.append(
            f'<line x1="{x}" x2="{x}" y1="{_y(low * 100)}" y2="{_y(high * 100)}" '
            f'stroke="{SERIES}" stroke-width="2" stroke-linecap="round"/>'
        )
        marks.append(
            f'<circle cx="{x}" cy="{y}" r="6" fill="{SERIES}" stroke="{SURFACE}" stroke-width="2"/>'
        )
        marks.append(_text(x + 13, y + 5, f"{share * 100:.0f}%", INK, "start", 16))
        marks.append(
            _text(x, BOTTOM + 26, "触らない" if force == 0 else f"{force} N", INK, "middle")
        )
    predicted = _x(report["predicted"])
    marks.append(
        f'<path d="M{predicted - 7} {BOTTOM + 40}h14l-7 -9z" fill="{INK}"/>'
        + _text(predicted, BOTTOM + 57, "予想: 半分が動き出す", INK, "middle", 13)
    )
    title = _text(
        LEFT - 50, 28, "背中を1秒押したあと、40秒以内に T が動き出した割合", INK, "start", 17
    )
    note = _text(RIGHT, 48, f"立ちすくみ {report['stalls']} 回。縦の線は 95% の幅", SOFT, "end", 13)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" '
        f'font-family="Hiragino Sans, Noto Sans JP, sans-serif">'
        f"<title>押した力と、動き出した割合</title>"
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{SURFACE}"/>{title}{note}{"".join(marks)}</svg>'
    )
    output = Path(sys.argv[1])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(svg + "\n", encoding="utf-8")
    print(output)


def _x(force: float) -> float:
    return LEFT + 55 + force / 80 * (RIGHT - LEFT - 130)


def _y(percent: float) -> float:
    return round(BOTTOM - percent / 100 * (BOTTOM - TOP), 1)


def _text(x: float, y: float, words: str, fill: str, anchor: str, size: int = 14) -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}">{words}</text>'


if __name__ == "__main__":
    main()
