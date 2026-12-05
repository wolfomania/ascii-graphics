"""Spring on the far side and the lake: the thaw spreads out from the horizon.

The hills, trees and sky turn from their winter look to their summer look from the horizon up,
and the lake from the far shore down to the near one. Each dot has its own second, a ragged
field built once; a frame only eases ``(t - when) / WIDTH``.
"""

from __future__ import annotations

import numpy as np

from ..noise import fbm, hash2

F32 = np.float32

# fmt: off
FAR = (21.5, 24.6)  # seconds at which the wave reaches the horizon's trees and the ridge's top
LAKE = (21.9, 23.9)  # ...and the far shore and the near shore of the lake
LAKE_WIDTH = 1.4  # seconds a dot of the lake takes to turn
WIDTH = 0.9  # seconds a dot takes to turn
RAGGED = 0.55  # how far the front strays from a straight line, in seconds
# fmt: on


def ease(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def far_when(rows: int, width: int, seed: int, ridge: float = 33.0) -> np.ndarray:
    """The second the wave reaches each dot above the water: the horizon first, the top last."""
    y, x = np.mgrid[0:rows, 0:width].astype(F32)
    u = np.clip((rows - 1 - y) / (rows - 1 - ridge), 0.0, 1.0)
    ragged = fbm(x * 0.045, y * 0.09, seed + 71) - 0.5
    return (
        FAR[0] + (FAR[1] - FAR[0]) * u + 2 * RAGGED * ragged + 0.3 * (hash2(x, y, seed + 72) - 0.5)
    ).astype(F32)


def lake_when(rows: int, width: int, seed: int) -> np.ndarray:
    """The second the wave reaches each dot of the lake rows, first at the far shore."""
    y, x = np.mgrid[0:rows, 0:width].astype(F32)
    u = y / max(rows - 1, 1)
    ragged = fbm(x * 0.05, y * 0.12, seed + 73) - 0.5
    return (LAKE[0] + (LAKE[1] - LAKE[0]) * u + 2 * RAGGED * ragged).astype(F32)


def thawed_water(tones: np.ndarray, when: np.ndarray, t: float) -> np.ndarray:
    """The lake's colour by row and column at ``t``, winter's tones turning to summer's where the
    wave has passed. ``tones`` holds the rows' colours in summer, autumn and winter."""
    share = ease((t - when) / LAKE_WIDTH)[..., None]
    return tones[2][:, None, :] * (1.0 - share) + tones[0][:, None, :] * share
