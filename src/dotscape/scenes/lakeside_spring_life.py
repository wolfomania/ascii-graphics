"""Spring's small signatures: flowers that open behind the green, mist off the lake, drips.

Everything is a closed form of the second ``t``: each flower, drip and patch of mist has its own
second in a table made once, and a frame eases between a few of them.
"""

from __future__ import annotations

import math

import numpy as np

from ..cells import splat
from ..noise import fbm, hash2, value2

F32 = np.float32


def ease(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


# ---- flowers ---------------------------------------------------------------------
# fmt: off
# (share of the flowers, colour, seconds after the grass wakes that it opens): the snowdrops
# come with the last snow, then yellow, then violet, then pink
KINDS = ((0.32, (244, 250, 255), -0.9), (0.30, (255, 226, 70), 0.5),
         (0.22, (178, 130, 236), 1.1), (0.16, (255, 150, 190), 1.6))
FLOWERS = 84  # how many are planted
APART = 2.2  # the least distance between two flowers, in dots
FADE = (26.7, 27.45)  # seconds in which the flowers close, each at its own second
# fmt: on


def plant(
    land: np.ndarray, melts: np.ndarray, wake: np.ndarray, sunlit: np.ndarray, seed: int, keep
) -> dict:
    """Where the flowers grow, their colours, and the seconds each one opens and closes."""
    ground = land & keep
    rows, cols = np.nonzero(ground)
    y, x = rows.astype(F32), cols.astype(F32)
    # patches: more flowers where a slow noise is high, and in the sun, not in the tree's shade
    patch = fbm(x * 0.06, y * 0.1, seed + 81)
    luck = hash2(cols, rows, seed + 82) * 0.25 + patch * 1.7 + sunlit[rows, cols] * 0.9
    order = np.argsort(-luck, kind="stable")
    picked: list[int] = []
    for i in order:
        if len(picked) >= FLOWERS:
            break
        if all((x[i] - x[j]) ** 2 + 1.6 * (y[i] - y[j]) ** 2 >= APART**2 for j in picked):
            picked.append(i)
    pick = np.array(picked, dtype=np.intp)
    x, y, rows, cols = x[pick], y[pick], rows[pick], cols[pick]
    r = hash2(cols, rows, seed + 83)
    cut = np.cumsum([k[0] for k in KINDS])
    kind = np.minimum(np.searchsorted(cut, r * cut[-1]), len(KINDS) - 1)
    colour = np.array([KINDS[k][1] for k in kind], F32).reshape(-1, 3) / 255
    delay = np.array([KINDS[k][2] for k in kind], F32)
    jitter = hash2(cols, rows, seed + 84)
    opens = np.maximum(
        wake[rows, cols] + delay + 0.5 * jitter, melts[rows, cols] - 0.3 + 0.4 * jitter
    )
    closes = FADE[0] + (FADE[1] - FADE[0]) * hash2(cols, rows, seed + 85)
    return clump(x, y, rows, cols, (colour, opens, closes), seed, ground)


def clump(x, y, rows, cols, timing: tuple, seed: int, ground: np.ndarray) -> dict:
    """Make each flower a clump of one to three dots, a little later each. A dot is added only
    where there is ground to grow on, so none lands on the trunk or off the picture."""
    colour, opens, closes = timing
    height, width = ground.shape
    extra = np.array([(1, 0), (-1, 0), (0, 1)])
    xs, ys, cs, os, ks = [x], [y], [colour], [opens], [closes]
    parents = [np.arange(len(x))]
    for k in range(len(extra)):
        col, row = cols + extra[k][0], rows + extra[k][1]
        take = (hash2(cols, rows, seed + 87 + k) < 0.55) & (col >= 0) & (col < width)
        take &= (row >= 0) & (row < height)
        take[take] = ground[row[take], col[take]]
        xs.append(x[take] + extra[k][0])
        ys.append(y[take] + extra[k][1])
        cs.append(colour[take] * 0.92)
        os.append(opens[take] + 0.12 * (k + 1))
        ks.append(closes[take])
        parents.append(np.flatnonzero(take))
    parent = np.concatenate(parents)
    dots = np.concatenate(xs)
    return {
        "x": dots,
        "y": np.concatenate(ys),
        "colour": np.concatenate(cs),
        "opens": np.concatenate(os).astype(F32),
        "closes": np.concatenate(ks).astype(F32),
        "big": np.zeros(len(dots), bool),
        "nod": hash2(cols[parent], rows[parent], seed + 86),
    }


def bloom(img: np.ndarray, f: dict, t: float, wind: float) -> int:
    """Blend the flowers open at ``t`` into ``img``; returns how many are open."""
    a = ease((t - f["opens"]) / 0.55) * (1.0 - ease((t - f["closes"]) / 0.45))
    live = a > 0.02
    if not live.any():
        return 0
    x, y, c, a = f["x"][live], f["y"][live], f["colour"][live], a[live]
    nod = np.floor(x + 0.5 + 0.8 * wind * (f["nod"][live] > 0.5))  # half of them nod in the wind
    splat(img, nod, y, c, 0.95 * a)
    big = f["big"][live]
    splat(img, nod[big] + 1, y[big], c[big] * 0.9, 0.8 * a[big])
    return int((a > 0.5).sum())


# ---- mist ------------------------------------------------------------------------
# fmt: off
MIST_RISE = (21.0, 22.8)  # seconds in which the mist gathers
MIST_FALL = (24.4, 26.4)  # ...and in which it thins to nothing
MIST_ROWS = (58, 122)  # rows it lies on
MIST_AT = (92.0, 15.0)  # its thickest row and its spread, in rows
MIST_CLOUD = (0.45, 0.30)  # least and most that a patch of mist covers
MIST_COLOUR = np.array((226, 240, 234), F32) / 255
DRIFT = 2.4  # dots a second that it drifts left
# fmt: on


def mist_tile(width: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Streaky noise and the band of rows it lies in, wider than the picture by what the mist
    drifts across the spring."""
    rows = MIST_ROWS[1] - MIST_ROWS[0]
    span = width + int(DRIFT * (MIST_FALL[1] - MIST_RISE[0])) + 4
    y, x = np.mgrid[0:rows, 0:span].astype(F32)
    n = 0.6 * value2(x * 0.03, y * 0.16, seed + 91) + 0.4 * value2(x * 0.08, y * 0.3, seed + 92)
    band = np.exp(-(((y + MIST_ROWS[0] - MIST_AT[0]) / MIST_AT[1]) ** 2))
    return (n, band.astype(F32))


def mist_level(t: float) -> float:
    rise = ease((t - MIST_RISE[0]) / (MIST_RISE[1] - MIST_RISE[0]))
    fall = 1.0 - ease((t - MIST_FALL[0]) / (MIST_FALL[1] - MIST_FALL[0]))
    return float(rise * fall)


def mist(img: np.ndarray, tile, t: float, width: int) -> np.ndarray:
    level = mist_level(t)
    if level <= 0:
        return img
    noise, band = tile
    shift = DRIFT * (t - MIST_RISE[0])
    k, frac = int(shift), shift - int(shift)
    n = noise[:, k : k + width] * (1.0 - frac) + noise[:, k + 1 : k + 1 + width] * frac
    cloud = np.clip((n - 0.40) / 0.22, 0.0, 1.0)
    alpha = (level * 0.48) * band[:, :width] * cloud
    r0, r1 = MIST_ROWS
    img[r0:r1] += (MIST_COLOUR - img[r0:r1]) * alpha[..., None]
    return img


# ---- drips -------------------------------------------------------------------------
# fmt: off
# where a bare strand's tip drips: (column, tip row, row of the water it lands on, first drip,
# seconds between drips)
DRIPS = ((12.7, 103.5, 112.0, 20.6, 1.3), (23.5, 96.5, 108.0, 21.0, 1.7),
         (7.0, 99.5, 110.0, 21.5, 1.5))
DRIP_UNTIL = 24.2  # the wood stops dripping
GRAVITY = 70.0  # rows a second, squared
DRIP = np.array((210, 232, 246), F32) / 255
# fmt: on


def drips(t: float):
    """Every drip in the air at ``t`` as (x, y), and every ring that a drop has started: (x, row,
    seconds since it landed)."""
    air, rings = [], []
    for x, top, water, first, gap in DRIPS:
        k = int((t - first) // gap)
        for n in (k - 1, k):
            born = first + n * gap
            if n < 0 or born > DRIP_UNTIL:
                continue
            fall = math.sqrt(2 * (water - top) / GRAVITY)
            age = t - born
            if 0 <= age < fall:
                air.append((x, top + 0.5 * GRAVITY * age * age))
            elif fall <= age < fall + 1.4:
                rings.append((x, water, age - fall))
    return air, rings
