"""When is a dog standing still in front of its load, and when has it started again?

One policy step is 0.5 s of the dog's time.
"""

from __future__ import annotations

import numpy as np

WINDOW = 40  # policy steps the stillness has to last: 20 s
DOG_RANGE_PX = 40.0  # about 1 m; the feet keep going, so the dog is never exactly still
T_RANGE_PX, T_RANGE_DEG = 1.0, 1.0
CARRIED = 0.90
RESTART_PX, RESTART_DEG = 5.0, 5.0
RESTART_WITHIN = 80  # policy steps: 40 s


def stalled(path: np.ndarray, coverage: np.ndarray) -> bool:
    """`path` rows are the T's x, y, angle and the dog's x, y (px, rad), up to now."""
    if len(path) <= WINDOW or np.max(coverage) >= CARRIED:
        return False
    recent = path[-WINDOW - 1 :]
    spread = np.ptp(recent, axis=0)
    turned = np.degrees(np.ptp(np.unwrap(recent[:, 2])))
    return bool(
        max(spread[0], spread[1]) < T_RANGE_PX
        and turned < T_RANGE_DEG
        and max(spread[3], spread[4]) < DOG_RANGE_PX
    )


def restarted(path: np.ndarray) -> int | None:
    """How many steps after the first row the T was really under way again, if it ever was."""
    moved = np.hypot(*(path[:, :2] - path[0, :2]).T)
    turned = np.abs(np.degrees(np.unwrap(path[:, 2]) - path[0, 2]))
    under_way = np.flatnonzero((moved > RESTART_PX) | (turned > RESTART_DEG))
    return int(under_way[0]) if len(under_way) else None
