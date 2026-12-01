"""The willow's strands: long thin curves that hang from the crown and the limbs.

Each strand is a curve x(y) with a slight bow. Leaf dots sit on both sides of it, thick near
the top and thinning to a ragged, beaded tip. All of it is built once, as lists of dots;
a frame only sways the dots and paints the ones that are still on.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..cells import rank
from ..noise import hash2, value2

F32 = np.float32
TAU = 2 * np.pi
SWAY_ROWS = 40.0  # rows below its top at which a strand swings furthest
SWAY_LEAVES = 0.65  # how far, in dots, the leaves swing at full wind
SWAY_BARE = 0.65  # ...and the bare strands
SWAY_LAG = 0.5  # seconds the strands trail behind the wind
CURTAIN_END = 58  # columns left of this are the curtain that hangs from the crown
CLUSTER_HEAD = 4.0  # rows above the limb at which the cluster's leaves start
CLUSTER_WIDE = 0.8  # how wide the cluster's band of leaves is, 1 being usual

# how the leaves sit on a strand
HALF = (3.0, 0.5)  # half width of the band of leaves at the top and at the tip
HOLES = (0.02, 0.2)  # share of that band left bare at the top and at the tip
WIDTH_NOISE = 0.8  # how much the band swells and shrinks along a strand
CLUMP = 0.6  # how much of the pattern of leaves is smooth along the strand, not dot by dot
CLUMP_RATE = (0.12, 0.6)  # how fast it changes from row to row at the top and at the tip
# the colour of a leaf: blotches, beads along the strand, each leaf; then the spread of the
# shades under the crown and at the tips
SHADE_NOISE = (0.65, 0.2, 0.32)
CONTRAST = (1.3, 0.9)
TINT = (
    (0.07, 0.07, 0.25),
    (0.19, 0.155, 0.17),
)  # leaf colour's stray from the ramp: summer, autumn
TIP_CLEAR = 0.55  # how much of the background shows through the leaves at the tips
AUTUMN_CLEAR = 0.45  # how much of that is gone by autumn

# how the leaves fall
FALL = (0.26, 0.85, 0.8)  # foliage with no leaves left on the strands, with all, and the easing
FALL_TIPS = 0.2  # how much more the tips lose their leaves first than the rest of a strand
SPRING_FROM = 17.0  # second of the year from which the foliage is on its way back
BUD = (0.72, 0.92)  # foliage at which the strands start to leaf out, and are in full leaf
BARE_SHOWS = (0.6, 0.3)  # foliage at which the bare strands start to show, and are plain
TONE = (0.9, 0.25, 0.075)  # bare strands: stretch, dot by dot, and offset of how lit they are

# ---- as measured in the original ---------------------------------------------------
# fmt: off
# bare strands, as seen in winter: (x at the top, top row, x at the tip, lowest row, bow,
# carries leaves); the bow is how far the middle of the strand bulges sideways
STALKS = (
    (2.3, 50, 0.7, 86, 0.0, 1), (2.0, 50, 7.0, 100, 1.5, 1), (9.6, 54, 7.4, 97, 1.6, 1),
    (14.5, 44, 12.7, 104, -2.3, 1), (14.0, 46, 15.6, 102, 0.0, 1), (26.0, 40, 23.5, 97, 0.0, 1),
    (32.0, 38, 31.0, 90, 0.0, 1), (34.0, 52, 32.2, 98, 0.0, 1), (45.5, 36, 42.9, 93, 0.0, 1),
    (46.0, 36, 46.0, 87, 0.0, 1), (48.5, 44, 48.8, 70, 0.0, 1), (50.8, 36, 48.7, 86, 0.0, 1),
    (54.0, 33, 53.9, 62, 0.0, 1), (54.0, 33, 57.0, 62, 0.0, 1), (57.7, 33, 58.5, 42, 0.0, 0),
    (60.0, 31, 59.0, 41, 0.0, 0), (61.6, 31, 60.5, 37, 0.0, 0),
    (78.9, 28, 78.9, 35, 0.0, 0), (85.1, 28, 85.1, 37, 0.0, 0), (97.5, 18, 97.5, 43, 0.0, 0),
)
# leafy strands of the curtain left of the swing: (x, lowest row, width)
CURTAIN = (
    (1.2, 93, 1.20), (3.4, 86, 1.20), (2.2, 87, 1.05), (7.2, 107, 0.45),
    (9.8, 85, 1.05), (12.4, 101, 1.15), (14.9, 108, 0.60), (17.4, 85, 1.10), (13.7, 108, 1.00),
    (18.9, 82, 1.60), (17.8, 84, 0.85), (20.9, 98, 0.95), (24.6, 96, 1.70), (21.7, 96, 0.90),
    (25.1, 102, 1.85), (29.6, 94, 1.75), (29.4, 101, 0.65), (30.5, 100, 1.95),
    (36.8, 78, 1.45), (37.9, 97, 1.95), (38.5, 83, 0.85), (41.1, 97, 1.35), (42.0, 95, 2.00),
    (44.8, 99, 1.40), (42.1, 100, 1.55), (48.0, 67, 0.50), (49.6, 72, 0.80), (52.2, 65, 0.75),
    (52.0, 63, 0.90), (57.1, 55, 1.00),
)
# strands right of the swing hang from the low limb: (x at the limb, x at the tip, lowest row)
CLUSTER = (
    (99.5, 99.5, 50), (102.0, 102.0, 53), (104.5, 104.8, 58), (106.5, 106.3, 62),
    (108.5, 108.8, 60), (110.5, 110.3, 58), (112.5, 112.0, 53),
)
# how light the curtain's leaves are, in percent, as measured in 8 x 8 blocks from (0, 40)
LIGHT = (
    (5, 24, 36, 26, 19, 35, 63, 60), (21, 44, 77, 55, 73, 67, 57, 57),
    (39, 75, 88, 76, 65, 54, 50, 51), (46, 75, 68, 46, 43, 52, 44, 45),
    (39, 46, 36, 37, 35, 48, 39, 42), (65, 59, 52, 47, 52, 64, 50, 39),
    (62, 60, 61, 59, 59, 58, 64, 51), (63, 65, 62, 60, 59, 59, 60, 64),
)
# fmt: on


def leaves_kept(foliage: float, spring: bool = False) -> float:
    """Share of the strands' leaves on at this foliage: early to go in autumn, late to return."""
    if spring:
        x = float(np.clip((foliage - BUD[0]) / (BUD[1] - BUD[0]), 0.0, 1.0))
        return x * x * (3.0 - 2.0 * x)
    return float(np.clip((foliage - FALL[0]) / (FALL[1] - FALL[0]), 0.0, 1.0)) ** FALL[2]


def bare_shown(foliage: float, spring: bool = False) -> float:
    """How plainly the bare strands show: not at all under full leaf, fully once it thins."""
    if spring:
        return 1.0 - leaves_kept(foliage, True)  # they hide as the new leaves come
    return float(np.clip((BARE_SHOWS[0] - foliage) / (BARE_SHOWS[0] - BARE_SHOWS[1]), 0.0, 1.0))


def lit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """How light the curtain's leaves are at (x, y), between the measured blocks."""
    table = np.array(LIGHT, F32) / 100
    gx = np.clip((x - 3.5) / 8.0, 0.0, table.shape[1] - 1.001)
    gy = np.clip((y - 43.5) / 8.0, 0.0, table.shape[0] - 1.001)
    i, j = gx.astype(int), gy.astype(int)
    fx, fy = gx - i, gy - j
    above = table[j, i] * (1 - fx) + table[j, i + 1] * fx
    below = table[j + 1, i] * (1 - fx) + table[j + 1, i + 1] * fx
    return above * (1 - fy) + below * fy


class Strands(NamedTuple):
    """One entry per strand: where it starts and ends, how it bows, what it carries."""

    x0: np.ndarray  # column at the top
    top: np.ndarray  # row where the strand itself starts
    x1: np.ndarray  # column at the tip
    tip: np.ndarray  # lowest row
    bow: np.ndarray  # how far the middle bulges sideways
    wide: np.ndarray  # how wide its band of leaves is, 1 being usual
    bare: np.ndarray  # still there once the leaves are gone
    leafy: np.ndarray  # carries leaves
    lead: np.ndarray  # first row of the leaves, which start higher up than the strand shows


def all_strands(seed: int, crown: np.ndarray, lower: np.ndarray) -> Strands:
    """The measured strands, then the leafy strands of the curtain and of the cluster.

    `crown` and `lower` are the row of the crown's edge and of the low limb in every column.
    """
    x0, top, x1, tip, bow, carries = np.array(STALKS, F32).T
    measured = np.stack([x0, top, x1, tip, bow, np.ones_like(x0)])
    cols = np.arange(len(crown))
    # the curtain: leafy strands between the measured ones, each with a look of its own
    x0, tip, wide = np.array(CURTAIN, F32).T
    k = np.arange(len(x0))
    r = [hash2(k, k * 0 + j, seed + 40 + j) for j in range(5)]
    top = np.interp(x0, cols, crown) - 3.0 - 2.0 * r[2]
    curtain = np.stack(
        [x0, top, x0 + 3.0 * (r[3] - 0.5), np.maximum(tip, top + 12), 1.2 * (r[4] - 0.5), wide]
    )
    # the cluster hangs from the underside of the low limb
    x0, x1, tip = np.array(CLUSTER, F32).T
    r = hash2(np.arange(len(x0)), 0, seed + 50)
    top = np.interp(x0, cols, lower) + 1.5
    tip = np.maximum(tip + 2.0 * (r - 0.5), top + 4.0)  # however low the limb hangs
    cluster = np.stack([x0, top, x1, tip, 0.6 * (r - 0.5), x0 * 0 + CLUSTER_WIDE])
    both = np.concatenate([measured, curtain, cluster], axis=1).astype(F32)
    n, first = both.shape[1], measured.shape[1]
    own = np.arange(n)
    bare = (own < first) | (own >= first + curtain.shape[1])  # the curtain is only leaves
    leafy = np.concatenate([carries > 0, np.ones(n - first, bool)])
    # the leaves of the curtain start under the crown, those of the cluster just above the
    # limb, and the strand itself at its limb
    x0, top = both[0], both[1]
    under = np.interp(x0, cols, crown) - 3.0
    lead = np.where(leafy & (x0 < CURTAIN_END), np.minimum(top, under), top)
    lead = np.where(own >= first + curtain.shape[1], top - CLUSTER_HEAD, lead)
    return Strands(*both, bare, leafy, lead.astype(F32))


def rows_of(s: Strands, first: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One entry per row of every strand, from `first` down: which strand and which row."""
    top = np.ceil(first)
    n = (np.floor(s.tip) - top).astype(int) + 1
    which = np.repeat(np.arange(len(n)), n)
    k = np.arange(n.sum()) - (np.cumsum(n) - n)[which]
    return which, (top[which] + k).astype(np.intp)


def spine(s: Strands, which: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Sideways position of each strand's middle line at each of its rows."""
    u = np.clip((y - s.top[which]) / np.maximum(s.tip - s.top, 1.0)[which], 0.0, 1.0)
    wobble = value2(which * 2.3, y * 0.09, seed + 60) - 0.5  # the strand is never quite smooth
    return s.x0[which] + (s.x1 - s.x0)[which] * u + 4.0 * s.bow[which] * u * (1.0 - u) + wobble


def leaf_band(s: Strands, which: np.ndarray, y: np.ndarray, u: np.ndarray, seed: int):
    """The leaves around each strand's spine: thick near the top, thin and patchy at the tip."""
    mid = spine(s, which, y, seed)
    side = np.tile(np.arange(-2, 3), len(y))  # five columns around the spine
    which, y, u, mid = (np.repeat(a, 5) for a in (which, y, u, mid))
    swell = 1.0 + WIDTH_NOISE * (value2(which * 3.1, y * 0.2, seed + 67) - 0.5)
    half = (HALF[0] + (HALF[1] - HALF[0]) * u) * swell * s.wide[which]
    gaps = HOLES[0] + (HOLES[1] - HOLES[0]) * u**1.5
    chance = (1.0 - gaps) * np.clip(half + 0.5 - np.abs(side), 0.0, 1.0)
    # leaves come in runs: a grain smooth along the strand, spread evenly, picks which are on
    col = mid + side
    rate = CLUMP_RATE[0] + (CLUMP_RATE[1] - CLUMP_RATE[0]) * u
    grain = CLUMP * value2(col * 0.7 + which * 3.7, y * rate, seed + 62)
    grain = grain + (1.0 - CLUMP) * hash2(which * 5 + side + 2, y, seed + 69)
    on = rank(grain, np.ones(len(y), bool)) < chance
    return which[on], y[on], u[on], col[on]


def leaf_shade(x: np.ndarray, y: np.ndarray, u: np.ndarray, which: np.ndarray, seed: int):
    """How light each leaf is: the light where it hangs, blotches, beads, noise of its own."""
    blotch = value2(x * 0.5, y * 0.2, seed + 63) - 0.5
    period = 2.4 + 1.2 * hash2(which, 0, seed + 68)
    bead = np.sin(TAU * y / period + 6.0 * which) * np.clip(2.0 * u - 0.6, 0.0, 1.0)
    own = hash2(np.floor(x), np.floor((y + which) / 2.0), seed + 64) - 0.5  # pairs of rows
    shade = lit(x, y) + SHADE_NOISE[0] * blotch + SHADE_NOISE[1] * bead + SHADE_NOISE[2] * own
    gain = CONTRAST[0] + (CONTRAST[1] - CONTRAST[0]) * np.clip((y - 70.0) / 30.0, 0.0, 1.0)
    return np.clip(0.5 + gain * (shade - 0.5), 0.0, 1.0)


def leaf_tint(x: np.ndarray, y: np.ndarray, u: np.ndarray, seed: int):
    """Each leaf's own hue, off the colour ramp, and how much of the sky or lake shows through."""
    cell = np.floor(x)
    tint = np.stack([hash2(cell, y, seed + 80 + c) - 0.5 for c in range(3)], axis=1)
    clear = np.clip((u - 0.5) / 0.5, 0.0, 1.0) * TIP_CLEAR * (0.5 + hash2(cell, y, seed + 83))
    return tint.astype(F32), (1.0 - clear).astype(F32)


def tint_scale(turn: float) -> np.ndarray:
    """How far leaves stray from the colour ramp: in blue in summer, every way by autumn."""
    summer, autumn = np.array(TINT, F32)
    return summer + (autumn - summer) * turn


def opacity(alpha: np.ndarray, turn: float) -> np.ndarray:
    """How much of each leaf shows: less of the background comes through once the leaves turn."""
    return 1.0 - (1.0 - alpha) * (1.0 - AUTUMN_CLEAR * turn)


def fall_order(x: np.ndarray, y: np.ndarray, u: np.ndarray, seed: int) -> np.ndarray:
    """When each leaf falls, from 0 (last) to 1 (first): the tips go first, patch by patch."""
    patches = value2(x * 0.8, y * 0.3, seed + 65)
    each = hash2(np.floor(x), y, seed + 66)
    key = FALL_TIPS * u + (1.0 - FALL_TIPS) * (0.6 * patches + 0.4 * each)
    return rank(key, np.ones(len(y), bool))


def grow_strands(seed: int, crown: np.ndarray, lower: np.ndarray):
    """Every leaf of every strand: {"x", "y", "fall"}, how light it is, where its strand starts."""
    s = all_strands(seed, crown, lower)
    which, y = rows_of(s, s.lead)
    keep = s.leafy[which]
    which, y = which[keep], y[keep]
    u = (y - s.lead[which]) / np.maximum(s.tip - s.lead, 1.0)[which]
    which, y, u, x = leaf_band(s, which, y, u, seed)
    tint, alpha = leaf_tint(x, y, u, seed)
    dots = {
        "x": x.astype(F32),
        "y": y,
        "fall": fall_order(x, y, u, seed),
        "tint": tint,
        "alpha": alpha,
    }
    return dots, leaf_shade(x, y, u, which, seed).astype(F32), s.top[which]


def bare_strands(seed: int, crown: np.ndarray, lower: np.ndarray) -> dict[str, np.ndarray]:
    """The dots of the strands that stay bare, which show once the leaves are gone."""
    s = all_strands(seed, crown, lower)
    which, y = rows_of(s, s.top)
    keep = s.bare[which]
    which, y = which[keep], y[keep]
    x = spine(s, which, y, seed)
    # a strand is thicker near its limb: here and there a second dot beside the first
    u = (y - s.top[which]) / np.maximum(s.tip - s.top, 1.0)[which]
    thick = value2(which * 2.9, y * 0.12, seed + 71) < 0.34 - 0.3 * u
    lean = np.where(hash2(which, 0, seed + 72) < 0.5, -1.0, 1.0)
    x = np.concatenate([x, (x + lean)[thick]])
    u = np.concatenate([u, u[thick]])
    which, y = np.concatenate([which, which[thick]]), np.concatenate([y, y[thick]])
    # the lower end breaks up into beads
    stays = hash2(which, y, seed + 74) >= 0.75 * np.clip((u - 0.6) / 0.4, 0.0, 1.0)
    which, y, x = which[stays], y[stays], x[stays]
    # light and dark stretches along each strand, from 0 (in shade) to 1 (lit)
    stretch = value2(which * 4.1, y * 0.45, seed + 66)
    tone = np.clip(TONE[0] * stretch + TONE[1] * hash2(which, y, seed + 73) - TONE[2], 0.0, 1.0)
    return {"x": x, "y": y, "top": s.top[which], "tone": tone}


def sway(dots: dict[str, np.ndarray], top: np.ndarray, wind: float, reach: float) -> np.ndarray:
    """Column of each dot once the wind has swung its strand; the lower ends swing most."""
    depth = np.clip((dots["y"] - top) / SWAY_ROWS, 0.0, 1.0) ** 1.5
    return np.floor(dots["x"] + reach * wind * depth + 0.5).astype(np.intp)
