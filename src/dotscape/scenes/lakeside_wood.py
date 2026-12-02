"""The willow's wood: its branches as tapered Bézier strokes, and the bark of its trunk.

Each branch is one cubic Bézier curve with a half thickness at its base and at its tip, so a
limb narrows as it runs out to its twigs. A stroke is rasterised by dense sampling: many soft
discs are laid along the curve and each dot keeps the strongest of them. The curves below
follow the branches of the original, dot by dot.
"""

from __future__ import annotations

import numpy as np

from ..cells import along
from ..noise import hash2, value2

F32 = np.float32
SPACING = 0.3  # dots between the samples along a stroke
SHARP = 3.0  # how steeply a stroke's coverage falls off past its edge, per dot
# how much of the sky a branch hides, by its half thickness, as measured in the bare winter crown
OPACITY = ((0.3, 1.0, 1.5, 2.0, 2.6), (0.8, 0.8, 0.83, 0.97, 1.0))

# fmt: off
# every branch: its four Bézier control points (x, y), then its half thickness at the base
# and at the tip. Limbs are the thick ones; twigs are thin enough to come out as dotted lines.
LIMBS = (
    (((111.6, 17.3), (113.0, 17.0), (112.6, 20.3), (114.3, 21.9)), 1.7, 3.3),
    (((116.5, 20.5), (115.9, 20.1), (115.9, 26.4), (117.4, 26.7)), 2.3, 1.6),
    (((109.7, 48.4), (110.4, 48.1), (115.3, 52.2), (114.6, 52.9)), 3.0, 1.4),
    (((111.6, 51.1), (115.4, 56.7), (118.1, 59.8), (115.5, 65.5)), 2.0, 0.8),
    (((105.6, 14.7), (111.3, 19.3), (109.0, 18.9), (110.1, 17.4)), 2.9, 2.8),
    (((106.6, 43.8), (108.1, 44.5), (107.9, 47.6), (109.4, 48.3)), 1.3, 1.7),
    (((98.2, 11.7), (101.9, 13.4), (98.5, 11.9), (102.0, 14.5)), 3.0, 2.5),
    (((103.7, 12.1), (101.4, 15.0), (100.5, 17.7), (96.8, 19.3)), 1.5, 0.2),
    (((102.5, 15.2), (102.4, 16.4), (104.5, 16.3), (105.0, 17.6)), 1.5, 0.9),
    (((100.4, 42.5), (100.9, 42.4), (101.6, 40.2), (102.0, 40.2)), 3.3, 1.7),
    (((102.0, 42.7), (104.9, 42.3), (104.5, 45.4), (106.0, 46.3)), 1.8, 3.3),
    (((91.0, 9.0), (95.9, 10.7), (93.5, 9.4), (97.5, 11.6)), 2.7, 2.7),
    (((88.3, 34.9), (92.1, 38.3), (95.8, 37.2), (101.4, 42.3)), 2.1, 2.1),
    (((85.5, 28.4), (89.0, 33.2), (88.9, 31.9), (88.5, 35.8)), 0.3, 2.1),
    (((83.7, 1.6), (83.1, 2.6), (84.6, 3.8), (84.1, 4.4)), 1.3, 0.2),
    (((84.4, 5.6), (83.6, 5.1), (81.8, 4.4), (81.3, 5.3)), 2.0, 2.7),
    (((85.2, 8.5), (87.6, 10.7), (83.8, 5.0), (90.7, 9.0)), 3.2, 2.4),
    (((86.5, 28.7), (85.6, 30.5), (84.8, 32.1), (84.0, 33.8)), 1.4, 0.4),
    (((84.2, 33.5), (84.6, 34.0), (84.0, 35.5), (83.8, 35.2)), 1.7, 1.7),
    (((78.9, 5.2), (81.3, 9.0), (79.1, 7.1), (81.9, 11.0)), 3.3, 0.3),
    (((81.6, 23.1), (79.3, 23.5), (79.5, 24.7), (78.7, 26.7)), 0.3, 1.3),
    (((74.7, 32.9), (78.4, 33.1), (80.4, 33.3), (83.6, 34.6)), 1.9, 1.7),
    (((76.0, 4.1), (72.5, 2.7), (73.7, 5.4), (74.5, 5.8)), 3.1, 3.1),
    (((68.3, 4.3), (67.1, 2.0), (63.9, 5.1), (61.9, 4.0)), 1.8, 2.8),
    (((69.5, 5.6), (66.7, 5.7), (68.2, 4.6), (68.4, 4.7)), 2.3, 2.6),
    (((60.2, 31.0), (62.8, 32.6), (68.4, 32.2), (75.1, 32.1)), 1.4, 1.3),
    (((61.0, 3.6), (60.6, 3.1), (57.8, 1.8), (58.0, 3.1)), 1.5, 1.9),
    (((61.1, 4.0), (61.1, 4.7), (61.9, 3.3), (61.4, 2.9)), 2.8, 1.5),
    (((57.4, 3.7), (53.4, 2.9), (48.7, 2.0), (46.5, 3.2)), 1.7, 1.8),
    (((52.0, 24.9), (54.7, 26.1), (54.9, 25.5), (55.7, 26.4)), 0.2, 1.3),
    (((58.1, 32.0), (56.2, 31.8), (54.5, 31.3), (52.9, 31.7)), 1.1, 1.4),
    (((49.5, 32.0), (50.4, 32.3), (51.7, 31.9), (53.2, 32.1)), 1.7, 1.8),
    (((45.4, 3.1), (45.5, 8.8), (46.7, 15.3), (44.4, 17.7)), 1.5, 0.5),
    (((49.7, 31.8), (49.4, 35.7), (49.6, 35.3), (47.2, 37.8)), 1.6, 0.5),
    (((49.0, 32.6), (44.5, 32.1), (41.3, 33.3), (37.1, 34.4)), 1.0, 1.3),
    (((26.8, 3.4), (33.2, 3.2), (39.2, 2.1), (44.2, 3.1)), 1.7, 1.7),
    (((27.0, 2.6), (22.8, 3.1), (20.5, 4.6), (15.5, 4.3)), 1.4, 1.6),
    (((11.0, 4.4), (12.5, 4.7), (13.9, 4.8), (15.1, 4.3)), 1.2, 1.3),
    (((15.0, 4.2), (15.0, 5.1), (15.0, 6.0), (14.8, 7.1)), 1.4, 0.3),
    (((3.9, 5.4), (5.9, 6.0), (8.0, 3.9), (11.1, 4.9)), 1.5, 1.2),
    (((3.4, 5.5), (2.1, 5.9), (1.3, 5.6), (0.2, 6.0)), 1.3, 1.0),
)
TWIGS = (
    (((110.6, 1.1), (108.9, 6.1), (108.8, 11.6), (107.7, 14.8)), 0.8, 1.0),
    (((111.0, 22.2), (111.1, 27.3), (111.3, 23.5), (108.8, 29.7)), 0.9, 0.7),
    (((109.8, 29.2), (110.1, 31.8), (109.4, 32.1), (110.1, 35.0)), 0.3, 0.2),
    (((108.4, 30.0), (107.5, 32.2), (106.4, 34.1), (105.0, 36.7)), 0.5, 0.7),
    (((103.4, 18.4), (102.9, 18.9), (101.4, 17.5), (102.2, 19.5)), 0.3, 0.6),
    (((100.2, 42.0), (100.2, 44.4), (99.9, 46.2), (100.1, 48.8)), 0.9, 0.8),
    (((95.2, 12.5), (94.5, 13.5), (95.4, 14.9), (94.6, 15.9)), 1.0, 0.1),
    (((96.0, 15.9), (96.2, 16.4), (94.5, 16.3), (94.0, 17.1)), 0.2, 0.3),
    (((96.5, 20.4), (97.1, 25.0), (98.1, 25.7), (95.0, 27.0)), 0.2, 0.2),
    (((90.4, 9.9), (89.8, 11.7), (89.9, 13.2), (90.0, 15.0)), 1.1, 0.6),
    (((90.8, 17.4), (91.8, 22.6), (92.6, 20.8), (87.3, 23.7)), 0.6, 1.2),
    (((87.3, 22.2), (90.7, 23.3), (94.1, 22.8), (96.7, 20.2)), 0.5, 0.9),
    (((87.7, 20.4), (88.4, 22.5), (93.5, 24.6), (95.5, 25.8)), 0.7, 0.4),
    (((88.6, 24.6), (88.6, 26.7), (87.1, 27.2), (85.8, 28.4)), 1.1, 0.4),
    (((83.6, 13.2), (84.0, 13.2), (82.3, 12.4), (83.0, 14.5)), 0.2, 0.6),
    (((82.8, 15.1), (83.5, 16.5), (80.8, 18.8), (81.9, 21.0)), 0.2, 0.5),
    (((83.4, 20.4), (83.9, 20.8), (86.0, 20.0), (87.6, 20.8)), 0.8, 0.0),
    (((87.5, 21.6), (85.1, 23.1), (83.1, 22.2), (81.1, 22.0)), 0.6, 0.8),
    (((83.3, 23.6), (84.8, 23.7), (86.5, 26.4), (86.0, 28.9)), 0.8, 0.3),
    (((78.0, 26.4), (82.0, 26.4), (82.8, 27.3), (84.9, 29.3)), 0.3, 0.9),
    (((84.6, 35.7), (85.6, 36.3), (86.9, 34.6), (88.1, 34.9)), 0.9, 1.1),
    (((77.5, 26.2), (77.8, 28.4), (75.5, 29.8), (73.3, 31.3)), 0.7, 0.2),
    (((60.3, 7.4), (61.5, 8.3), (60.8, 9.6), (60.2, 10.7)), 0.4, 0.2),
    (((56.7, 8.9), (58.3, 9.3), (58.6, 10.6), (60.3, 11.1)), 0.2, 0.2),
    (((59.7, 11.1), (58.6, 15.3), (57.0, 18.5), (55.5, 21.5)), 0.2, 0.4),
    (((57.0, 26.7), (57.8, 28.1), (60.0, 28.3), (60.0, 29.4)), 0.8, 0.3),
    (((58.1, 31.5), (58.4, 34.8), (58.4, 36.5), (58.5, 40.8)), 0.3, 0.5),
    (((55.6, 20.7), (55.9, 23.1), (57.4, 24.6), (57.5, 26.2)), 0.5, 0.3),
    (((53.2, 32.5), (53.2, 33.9), (53.4, 35.3), (53.2, 36.7)), 0.2, 0.4),
    (((43.9, 18.0), (44.4, 22.7), (44.1, 22.9), (45.0, 27.9)), 0.3, 0.2),
    (((37.6, 33.5), (38.1, 39.2), (33.5, 43.7), (31.6, 47.9)), 0.9, 0.5),
    (((36.9, 34.3), (31.6, 34.8), (27.5, 36.5), (22.4, 37.3)), 1.1, 0.6),
    (((28.6, 3.3), (27.0, 7.6), (25.1, 7.9), (21.0, 9.5)), 0.3, 0.6),
    (((22.4, 10.1), (21.5, 16.5), (18.3, 15.9), (22.1, 19.9)), 0.5, 0.2),
    (((24.2, 37.7), (20.3, 41.6), (22.4, 40.6), (18.6, 40.6)), 1.0, 0.1),
    (((20.9, 55.8), (21.9, 57.2), (22.3, 57.7), (21.0, 60.1)), 0.5, 0.3),
    (((22.0, 37.8), (17.5, 39.5), (18.3, 38.5), (19.0, 43.0)), 0.7, 0.2),
    (((12.7, 41.5), (14.4, 39.9), (16.4, 42.1), (17.3, 39.0)), 1.0, 0.9),
    (((17.9, 42.1), (18.3, 43.8), (15.8, 44.9), (14.3, 46.1)), 0.3, 0.7),
    (((8.9, 33.0), (8.8, 36.4), (10.8, 38.3), (12.6, 41.1)), 0.2, 0.3),
    (((11.8, 42.5), (11.1, 44.3), (8.4, 46.5), (7.2, 49.1)), 0.6, 0.5),
    (((12.9, 5.1), (10.1, 9.2), (5.7, 10.1), (2.2, 15.6)), 0.3, 0.6),
    (((11.5, 41.9), (4.4, 43.2), (1.0, 45.8), (0.4, 54.3)), 0.5, 0.8),
    (((7.1, 49.1), (6.1, 50.9), (5.5, 52.7), (3.7, 53.8)), 0.8, 0.4),
    (((6.8, 49.7), (8.6, 51.0), (9.1, 51.5), (9.0, 54.3)), 0.2, 0.2),
    (((1.9, 1.5), (3.0, 2.3), (3.0, 3.3), (3.1, 5.0)), 0.9, 0.6),
    (((-0.2, 56.3), (1.5, 55.1), (2.3, 54.7), (2.2, 55.7)), 0.3, 0.4),
)
# fmt: on


# fmt: off
# fine twigs, too thin and too many to trace as strokes: the dots they cross in the bare
# crown before the snow, as measured. One hex number per row from the top; the bit for
# column x is bit FINE_WIDTH - 1 - x.
FINE_WIDTH = 112
FINE_TWIGS = (
    "600001dc4105d574553558000003",
    "100129bf6432030df583e0000000",
    "0501fa0000000000070004000000",
    "0ffe000000000000000006000004",
    "2400000000000000000003400000",
    "0000000000000000000000c00000",
    "00000020000001000000001d0000",
    "0022c0c000000034000000038000",
    "00043f0000000040000000006008",
    "0788000000000000200020000400",
    "fa10080000000088300020000310",
    "0400080000000000000000400072",
    "0800000000000032000010500011",
    "d000000000000004000021820002",
    "6000080000000000000040400003",
    "400010000000002000000000c000",
    "0000080000000000000000120000",
    "0000000000090040000024011000",
    "800004000001000000000c006000",
    "8000020000000080000008808000",
    "0000000000003400000000000000",
    "0000000000001e00000447663200",
    "0000000000200500000200000200",
    "0000000000100240000100010200",
    "0000000000100d00000800022004",
    "0000000000200200000622308082",
    "000000000044002000006100c240",
    "000000000080401000000800c204",
    "0000000000005e0800080000c200",
    "000000000003000400000000c008",
    "0000000000005ff3ffe10000c020",
    "00000000013f800000028000c010",
    "0040000005c0000000001120c200",
    "0000000068000000000003008220",
    "0000000780001042000000180204",
    "0000001800008002000000068000",
)
# fmt: on


def fine_twigs(rows: int, width: int, table: tuple[str, ...] = FINE_TWIGS) -> np.ndarray:
    """Dots crossed by a fine twig, as a (rows, width) mask."""
    out = np.zeros((rows, width), bool)
    for y, word in enumerate(table[:rows]):
        bits = int(word, 16)
        for x in range(min(width, FINE_WIDTH)):
            out[y, x] = bool((bits >> (FINE_WIDTH - 1 - x)) & 1)
    return out


def bezier(points, u) -> np.ndarray:
    """Points of a cubic Bézier curve at parameters ``u`` in [0, 1], shape (n, 2)."""
    p0, p1, p2, p3 = (np.asarray(p, F32) for p in points)
    u = np.asarray(u, F32)[:, None]
    v = 1.0 - u
    return v**3 * p0 + 3 * v * v * u * p1 + 3 * v * u * u * p2 + u**3 * p3


def stroke(
    x,
    y,
    points,
    base: float,
    tip: float,
    out: np.ndarray | None = None,
    width: np.ndarray | None = None,
) -> np.ndarray:
    """Coverage of a tapered stroke along a Bézier curve, crisp like the dots of the original.

    A dot is covered once it lies within the half thickness of the curve; the edge itself fades
    over a third of a dot. With ``out`` the stroke is merged into that array, by maximum. With
    ``width`` the stroke's half thickness is written at each dot it covers, unless a thicker
    stroke got there first.
    """
    length = float(np.hypot(*np.diff(np.asarray(points, F32), axis=0).T).sum())
    u = np.linspace(0.0, 1.0, max(int(length / SPACING) + 2, 8), dtype=F32)
    centre = bezier(points, u)
    radius = base + (tip - base) * u
    cover = np.zeros(x.shape, F32) if out is None else out
    # only the dots within reach of the curve are worth measuring
    reach = max(base, tip) + 1.0
    lo, hi = centre.min(axis=0) - reach, centre.max(axis=0) + reach
    cols = np.nonzero((x[0] >= lo[0]) & (x[0] <= hi[0]))[0]
    rows = np.nonzero((y[:, 0] >= lo[1]) & (y[:, 0] <= hi[1]))[0]
    if len(cols) == 0 or len(rows) == 0:
        return cover
    window = np.ix_(rows, cols)
    dist = np.hypot(x[window][..., None] - centre[:, 0], y[window][..., None] - centre[:, 1])
    edge = np.clip((radius - dist) * SHARP + 0.5, 0.0, 1.0)
    cover[window] = np.maximum(cover[window], edge.max(-1))
    if width is not None:
        reached = np.where(dist < radius, radius, 0.0).max(-1)
        width[window] = np.maximum(width[window], reached)
    return cover


def paint(x, y, branches, width: np.ndarray | None = None) -> np.ndarray:
    """Soft coverage of many branches, the strongest at each dot; ``width`` as for ``stroke``."""
    cover = np.zeros(x.shape, F32)
    for points, base, tip in branches:
        stroke(x, y, points, base, tip, out=cover, width=width)
    return cover


# ---- branches in front of the leaves ---------------------------------------------------
# fmt: off
# where a limb or twig passes in front of the leaves, as measured: the dots on a branch that
# show wood in over half of the original's summer frames, as (row, first column, last column)
FRONT_WOOD = (
    (2, 24, 26), (4, 22, 22), (9, 109, 109), (10, 108, 108), (11, 108, 108), (12, 105, 106),
    (12, 108, 109), (13, 105, 107), (13, 109, 109), (14, 105, 109), (15, 103, 105),
    (15, 107, 108), (16, 103, 108), (17, 102, 102), (17, 104, 104), (17, 106, 108),
    (18, 105, 106), (18, 110, 110), (21, 109, 110), (24, 111, 112), (25, 94, 94), (25, 111, 111),
    (25, 116, 116), (26, 110, 111), (27, 110, 110), (28, 110, 110), (31, 68, 72), (31, 74, 74),
    (32, 68, 73), (33, 67, 69), (33, 71, 75), (33, 81, 81), (34, 74, 74), (35, 81, 82),
    (36, 91, 92), (37, 90, 95), (38, 91, 95), (39, 93, 96), (39, 100, 101), (40, 99, 101),
    (40, 103, 103), (41, 99, 100), (41, 103, 104), (42, 98, 101), (42, 105, 105), (43, 98, 104),
    (44, 98, 105), (44, 108, 108), (45, 99, 100), (45, 104, 105), (46, 103, 104), (47, 100, 100),
    (47, 103, 103), (47, 105, 105), (48, 112, 113), (49, 110, 114), (50, 111, 115),
    (51, 110, 115), (52, 110, 116), (53, 111, 115), (54, 0, 0), (54, 112, 115), (55, 0, 0),
    (55, 113, 115), (56, 113, 115), (57, 114, 115), (58, 115, 115), (59, 115, 115),
    (65, 115, 115),
)
# fmt: on
FRONT_COVER = 0.9  # how much of a leafy dot a branch in front of the leaves hides


def front_wood(rows: int, width: int, runs=FRONT_WOOD) -> np.ndarray:
    """The dots where a branch passes in front of the leaves, as a boolean table."""
    out = np.zeros((rows, width), bool)
    for row, first, last in runs:
        out[row, first : last + 1] = True
    return out


# ---- light on the wood ---------------------------------------------------------------
# grey level (0-255) of the trunk's bark every 8 rows, just inside its left edge and in its middle
SIDE = (57, 44, 30, 38, 52, 52, 47, 47, 36, 24, 24, 22, 22, 19, 39, 56)
MIDDLE = (32, 25, 16, 13, 13, 13, 18, 16, 14, 13, 12, 12, 12, 16, 13, 19)
# how much of the side light is left 1, 2, ... 10 dots in from the left edge
REACH = tuple(enumerate((1.5, 1.0, 0.85, 0.65, 0.55, 0.55, 0.4, 0.25, 0.1, 0.0), 1))
BRIGHTEST = 112.0  # the grey level that the bark ramp ends on


def bark_light(x: np.ndarray, y: np.ndarray, edge: np.ndarray, seed: int) -> np.ndarray:
    """How bright each dot of the trunk is, from 0 (black) to 1: a lit rim along its left edge,
    light fading into the shade, and bark that runs lighter and darker in short streaks down it.

    ``edge`` is the first column of the trunk in every row.
    """
    u = x - edge[:, None]  # dots in from the left edge
    band = np.arange(len(SIDE)) * 8.0 + 4.0
    side = np.interp(y[:, :1], band, SIDE)
    middle = np.interp(y[:, :1], band, MIDDLE)
    light = middle + (side - middle) * along(REACH, u)
    light = np.where(u < 0.5, 40.0 + 1.2 * side, light)  # the rim
    # every column has its own noise, stretched down the trunk, plus some grain on each dot
    streak = (value2(x, y * 0.2, seed) - 0.5) / 0.25
    grain = (hash2(x, y, seed) - 0.5) / 0.29
    lit = light * np.exp(0.22 * (0.8 * streak + 0.6 * grain)) / BRIGHTEST
    return np.clip(lit, 0.0, 1.0).astype(F32)


def wood_alpha(wood: np.ndarray, width: np.ndarray) -> np.ndarray:
    """How much of each dot is wood, given the half thickness of the branch there. In the
    original only the thick limbs are solid: thinner ones and twigs let some of the sky
    through, and a rim or a lone dot a little more, the fewer wooden dots touch it."""
    solid = wood > 0.5
    touching = np.zeros(wood.shape, F32)
    touching[1:] += solid[:-1]
    touching[:-1] += solid[1:]
    touching[:, 1:] += solid[:, :-1]
    touching[:, :-1] += solid[:, 1:]
    stops = np.interp(width, *OPACITY).astype(F32)
    return wood * stops * (0.84 + 0.04 * touching)


def wood_light(wood: np.ndarray, grain: np.ndarray) -> np.ndarray:
    """How lit each dot of the limbs and twigs is, around 1: brighter along the upper edge,
    darker underneath, and a little uneven along the length."""
    above, below = np.zeros_like(wood), np.zeros_like(wood)
    above[1:], below[:-1] = wood[:-1], wood[1:]
    top = np.clip(wood - above, 0.0, 1.0)  # the dot above is bare: the sun lands here
    underside = np.clip(wood - below, 0.0, 1.0)
    return (1.0 + 0.2 * top - 0.12 * underside + 0.4 * (grain - 0.5)).astype(F32)
