"""The willow's strands: long thin curves that hang from the crown and the limbs.

The curtain on the left is a skirt of leaves, unbroken from the crown down to a ragged edge,
and below that edge the strands go on alone, as ribbons of leaves a few dots wide with clear
gaps between them. Higher up the same strands show through the skirt as its bright ribbons.
How light each leaf is comes from a map measured in the original, patch by patch, spread as
widely as the original's leaves are. Each strand is a curve x(y) with a slight bow. All of it
is built once, as lists of dots; a frame only swings the dots and paints the ones still on.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..cells import rank
from ..noise import hash2, value2

F32 = np.float32
TAU = 2 * np.pi
YEAR = 21.0  # seconds before the year starts again, as in the scene
SWAY_ROWS = 40.0  # rows below its top at which a bare strand swings furthest
SWAY_BARE = 0.65  # how far, in dots, the bare strands swing at full wind
SWAY_LAG = 0.5  # seconds the strands trail behind the wind
CURTAIN_END = 58  # columns left of this are the curtain that hangs from the crown
CLUSTER_HEAD = 4.0  # rows above the limb at which the cluster's leaves start
CLUSTER_WIDE = 0.8  # how wide the cluster's band of leaves is, 1 being usual

# how the leaves of the cluster sit on a strand
HALF = (3.0, 0.5)  # half width of the band of leaves at the top and at the tip
HOLES = (0.02, 0.2)  # share of that band left bare at the top and at the tip
WIDTH_NOISE = 0.8  # how much the band swells and shrinks along a strand
CLUMP = 0.6  # how much of the pattern of leaves is smooth along the strand, not dot by dot
CLUMP_RATE = (0.12, 0.6)  # how fast it changes from row to row at the top and at the tip

# how the curtain hangs: a skirt of leaves, and ribbons that carry on below it
MASS_FROM = -8  # first column of the skirt; it reaches past the picture, for the wind to bring in
MASS_ABOVE = 3  # rows above the crown's edge at which the skirt starts, tucked under the crown
SKIRT_ROW = 83  # row at which the skirt ends, and the ribbons go on alone
SKIRT_RAGGED = 1.5  # how far, in rows, the skirt's lower edge strays up and down from its line
FRAY = (0.46, 5.0)  # share of its leaves the skirt loses at its lower edge, and over how many rows
RIBBON_SWELL = 0.3  # how much a ribbon swells and shrinks along its length
CORE_FROM = 62  # row from which the strands show as brighter cores within the skirt
BEADS = 3  # rows at the tip of a ribbon over which it breaks up into beads
TAIL_HOLES = (0.01, 0.08)  # share of a tail's leaves that are missing, at its top and at its tip
TAIL_NARROWS = 8.0  # rows below the skirt over which a tail narrows from its width there to its own

# the colour of a leaf, as a shade from 0 (darkest) to 1 (lightest) along its colour ramp
# how far the curtain's leaves stray from the measured light: in streaks down the strands, in
# beads along the tails, and each leaf of its own
STRAY = (0.2, 0.1, 0.1)
STREAK_RATE = (0.6, 0.12)  # how fast the streaks change along a row and down a column
FLECK = (0.35, 0.35, 0.3)  # how much the lighter leaves differ dot by dot, from which shade up,
# and the shade that none of them falls below
CLUSTER_SHADE = (0.65, 0.2, 0.32)  # the cluster's: blotches, beads along the strand, each leaf
CLUSTER_BLOTCH = (0.5, 0.2)  # how fast its blotches change along a row and down a column
CLUSTER_CONTRAST = 1.3  # how far its shades are spread about the middle one
TINT = (
    (0.07, 0.07, 0.25),
    (0.19, 0.155, 0.17),
)  # leaf colour's stray from the ramp: summer, autumn
TINT_DARK = (0.0, 0.5)  # leaves in the dark stray less from the ramp: how little, below what shade
# in summer the haze shows through many of the darker leaves: the share of the darkest it shows
# through, the shade above which it never does, and how much of it shows
VEIL = (0.9, 0.65, 0.4)
VEIL_ROWS = (50, 56, 69, 72, 77, 80, 83, 87, 90)  # rows at which that share is scaled...
VEIL_SCALE = (0.0, 1.0, 1.0, 0.1, 0.1, 1.2, 3.0, 3.0, 0.0)  # ...by these, steadily in between
# the outer dots of a tail are veiled too: how much haze shows, and how many dots from the
# middle of the tail they start to be
HALO = (0.8, 0.5)
HAZE = (140, 170, 142)  # what shows through a veiled leaf: its red, green and blue out of 255
# how much of the background shows through the leaves
TIP_CLEAR = 0.55  # at the tips of the strands
TIP_FROM = 0.8  # how far down a strand, as a share, its leaves start to let it through
AUTUMN_CLEAR = 0.45  # how much of all that is gone by autumn

# how the leaves swing
SWAY_FROM = 74.0  # row of the curtain from which it starts to swing...
SWAY_SPAN = 14.0  # ...and rows below that at which it swings furthest
SWAY_EASE = 12.0  # rows below the skirt over which each strand takes up its own swing

# how the leaves fall
FALL = (0.26, 0.85, 0.8)  # foliage with no leaves left on the strands, with all, and the easing
FALL_TIPS = 0.2  # how much more the tips lose their leaves first than the rest of a strand
SPRING_FROM = 17.0  # second of the year from which the foliage is on its way back
BUD = (0.72, 0.92)  # foliage at which the strands start to leaf out, and are in full leaf
BARE_SHOWS = (0.6, 0.3)  # foliage at which the bare strands start to show, and are plain
TONE = (0.9, 0.25, 0.075)  # bare strands: stretch, dot by dot, and offset of how lit they are

# ---- as measured in the original ---------------------------------------------------
# fmt: off
# bare strands, as seen in winter: (x at the top, top row, x at the tip, lowest row, bow);
# the bow is how far the middle of the strand bulges sideways
STALKS = (
    (2.3, 50, 0.7, 86, 0.0), (2.0, 50, 7.0, 100, 1.5), (9.6, 54, 7.4, 97, 1.6),
    (14.5, 44, 12.7, 104, -2.3), (14.0, 46, 15.6, 102, 0.0), (26.0, 40, 23.5, 97, 0.0),
    (32.0, 38, 31.0, 90, 0.0), (34.0, 52, 32.2, 98, 0.0), (45.5, 36, 42.9, 93, 0.0),
    (46.0, 36, 46.0, 87, 0.0), (48.5, 44, 48.8, 70, 0.0), (50.8, 36, 48.7, 86, 0.0),
    (54.0, 33, 53.9, 62, 0.0), (54.0, 33, 57.0, 62, 0.0), (57.7, 33, 58.5, 42, 0.0),
    (60.0, 31, 59.0, 41, 0.0), (61.6, 31, 60.5, 37, 0.0),
    (78.9, 28, 78.9, 35, 0.0), (85.1, 28, 85.1, 37, 0.0), (97.5, 18, 97.5, 43, 0.0),
)
# the lower edge of the skirt: (column, row of its lowest leaf)
SKIRT = (
    (-8, 83), (48, 83), (49, 76), (52, 72), (56, 68), (58, 66),
)
# thin gaps through the skirt: (first column, last column, first row)
SLITS = ((20, 20, 74),)
# the brighter strands within the skirt: (column, width in dots, lean in columns per ten rows)
CORES = (
    (1.5, 3.0, 0.0), (9.5, 4.0, 0.1), (14.7, 5.0, -0.6), (23.5, 4.0, 0.0), (28.0, 3.0, 0.0),
    (32.0, 3.0, 0.25), (41.5, 8.0, 0.15),
)
# the tails that hang on below the skirt, each narrowing from a mass at the skirt to a strand of
# its own: (column at the skirt, width there and width of the strand in dots, first row, lowest
# row, lean in columns per ten rows, how far it swings)
TAILS = (
    (2.5, 3.0, 1.5, 84, 87, 0.0, 1.0), (9.0, 2.0, 1.0, 84, 91, 0.1, 1.5),
    (13.5, 10.0, 3.0, 84, 102, 0.0, 1.0), (19.0, 3.0, 2.0, 84, 101, 0.0, 1.0),
    (22.0, 3.0, 1.5, 84, 97, 0.0, 1.5), (30.5, 10.0, 3.0, 84, 101, 1.0, 1.0),
    (35.5, 1.5, 1.0, 90, 97, 0.0, 1.0), (36.5, 2.0, 1.0, 84, 87, 0.0, 1.0),
    (43.5, 10.0, 2.0, 84, 92, 0.0, 1.0), (47.0, 3.0, 1.5, 84, 87, 0.0, 1.0),
)
# strands right of the swing hang from the low limb: (x at the limb, x at the tip, lowest row)
CLUSTER = (
    (99.5, 99.5, 50), (102.0, 102.0, 53), (104.5, 104.8, 58), (106.5, 106.3, 62),
    (108.5, 108.8, 60), (110.5, 110.3, 58), (112.5, 112.0, 53),
)
# the gusts, as measured: (second, how far the lowest rows of the curtain are blown, in dots)
GUST = (
    (0.0, 0.0), (3.3, 0.0), (3.9, -1.7), (4.5, -3.3), (5.1, -3.5), (5.7, -1.7), (6.3, 0.5),
    (6.9, 1.6), (7.8, 2.0), (8.4, 3.0), (9.3, 3.25), (9.9, 2.2), (10.5, -0.3), (11.1, -1.1),
    (12.5, 0.0),
)
# how light the skirt's leaves are, as measured: one digit, 0 (darkest) to 9 (lightest), for each
# patch of dots one wide and two high, from row SKIRT_LIGHT_ROW and column 0 (the original's light
# on leaves, from the frames of summer and of autumn, each turned to a shade by its colour ramp)
SKIRT_LIGHT_ROW = 36
TAIL_LIGHT = 0.5  # how light the leaves of the tails, below that map, are
SKIRT_LIGHT = (
    "8653322111111101000110000000100000000000000000000001112224",
    "8532322321000000000000000001010101100000100000000011222245",
    "2212311111110001100000000000000010000000000000011235667655",
    "1010000122212432232112111001000000000000000011123567775544",
    "0000000122122333445444222222222211011112112224567788655533",
    "1000000112123334656556655545555433234445456677788877655333",
    "0000000011123466767767776556545576656677667898886677666432",
    "0111100112222335677877765544556887776765687786565545555332",
    "1222222333222467778877655433443788886666346654554455655543",
    "0453554355665478889887765433446778876544565464566443554432",
    "2432223445678989998887765555467788866565445555555453555542",
    "3553322346667878998887666656776789856444554455444454444332",
    "3542222246776688998877777777788888645465545666654443444332",
    "5652432345578888989888888888888988555544545554335543343332",
    "3553346576777778898887875766763544334555545655544333433322",
    "3443445787667778887777654344453443334445444444335433322222",
    "3343333578766777766433433333333322323445545656532322112222",
    "2232111387854756663112332223453222223324334333322111101122",
    "2223111145545444311001232223333221111123435544442111001111",
    "2222101132223345511001231222333222222223446433321000101111",
    "2233211233333233311111221234532221222122336332221100010111",
    "2222222234334345511111232233443222233223356443322111111222",
    "3355544454444444432222343344433223323333455533332322222233",
    "3434565555445667654333343444444433333444667765443422222345",
)
# how light the curtain's leaves are around some rows, as measured: the shade that the leaves lie
# below in SHADE_AT percent of them, from the darkest to the lightest
SHADE_AT = (0, 5, 10, 25, 50, 75, 90, 95, 100)
SHADE_LEVELS = (
    (47, (0.00, 0.00, 0.00, 0.00, 0.24, 0.51, 0.83, 0.83, 1.00)),
    (53, (0.00, 0.00, 0.00, 0.31, 0.52, 0.86, 0.86, 0.86, 1.00)),
    (59, (0.00, 0.16, 0.23, 0.23, 0.50, 0.92, 0.92, 0.92, 1.00)),
    (65, (0.00, 0.22, 0.22, 0.22, 0.33, 0.83, 0.90, 0.90, 1.00)),
    (71, (0.00, 0.04, 0.05, 0.09, 0.16, 0.77, 0.77, 0.77, 1.00)),
    (77, (0.00, 0.04, 0.04, 0.18, 0.18, 0.83, 0.83, 0.83, 1.00)),
    (83, (0.00, 0.13, 0.13, 0.13, 0.31, 0.71, 0.71, 0.76, 1.00)),
    (89, (0.00, 0.17, 0.20, 0.23, 0.53, 0.86, 0.93, 0.94, 1.00)),
    (97, (0.00, 0.22, 0.54, 0.54, 0.78, 0.85, 0.85, 0.94, 1.00)),
)
# how light the cluster's leaves are, in percent, as measured: from row 43.5 on, every eight rows
CLUSTER_LIGHT_ROW = 43.5
CLUSTER_LIGHT = (60, 57, 51, 45)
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


def gust(t: float) -> float:
    """How far the lowest rows of the curtain are blown at second ``t``, in dots."""
    ts, dots = np.array(GUST, F32).T
    return float(np.interp(t, ts, dots, period=YEAR))


def skirt_light(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """How light the curtain's leaves are at (x, y), from the measured patches: 0 to 1."""
    table = np.array([[int(d) for d in row] for row in SKIRT_LIGHT], F32) / 9.0
    col = np.clip(np.floor(x + 0.5).astype(int), 0, table.shape[1] - 1)
    row = np.maximum((np.floor(y).astype(int) - SKIRT_LIGHT_ROW) // 2, 0)
    return np.where(row < len(table), table[np.minimum(row, len(table) - 1), col], TAIL_LIGHT)


def cluster_light(y: np.ndarray) -> np.ndarray:
    """How light the cluster's leaves are at row y, between the measured rows: 0 to 1."""
    rows = CLUSTER_LIGHT_ROW + 8.0 * np.arange(len(CLUSTER_LIGHT))
    return np.interp(y, rows, np.array(CLUSTER_LIGHT, F32) / 100.0)


class Strands(NamedTuple):
    """One entry per strand: where it starts and ends, how it bows, what it carries."""

    x0: np.ndarray  # column at the top
    top: np.ndarray  # row where the strand itself starts
    x1: np.ndarray  # column at the tip
    tip: np.ndarray  # lowest row
    bow: np.ndarray  # how far the middle bulges sideways
    wide: np.ndarray  # how wide its band of leaves is, 1 being usual
    swing: np.ndarray  # how far it swings, 1 being usual
    taper: np.ndarray  # how wide its ribbon is at the tip, as a share of its width at the skirt
    bare: np.ndarray  # still there once the leaves are gone
    leafy: np.ndarray  # carries leaves
    ribbon: np.ndarray  # its leaves make a solid ribbon, not a loose band
    lead: np.ndarray  # first row of its leaves: the cluster's start above the limb


def all_strands(seed: int, crown: np.ndarray, lower: np.ndarray) -> Strands:
    """The measured bare strands, then the ribbons of the curtain and the cluster's strands.

    `crown` and `lower` are the row of the crown's edge and of the low limb in every column.
    """
    x0, top, x1, tip, bow = np.array(STALKS, F32).T
    one = np.ones_like(x0)
    measured = np.stack([x0, top, x1, tip, bow, one, one, one])
    cols = np.arange(len(crown))
    # the curtain: the cores through the skirt, then the tails that hang on below it
    x, wide, lean = np.array(CORES, F32).T
    zero, one = x * 0, x * 0 + 1
    lean_to_skirt = lean * (SKIRT_ROW - CORE_FROM) / 10.0
    top, tip = zero + CORE_FROM, zero + SKIRT_ROW
    cores = np.stack([x - lean_to_skirt, top, x, tip, zero, wide, one, one])
    x, wide, thin, top, tip, lean, swing = np.array(TAILS, F32).T
    tails = np.stack([x, top, x + lean * (tip - top) / 10.0, tip, x * 0, wide, swing, thin / wide])
    curtain = np.concatenate([cores, tails], axis=1)
    # the cluster hangs from the underside of the low limb
    x0, x1, tip = np.array(CLUSTER, F32).T
    r = hash2(np.arange(len(x0)), 0, seed + 50)
    top = np.interp(x0, cols, lower) + 1.5
    tip = np.maximum(tip + 2.0 * (r - 0.5), top + 4.0)  # however low the limb hangs
    zero, one = x0 * 0, x0 * 0 + 1
    cluster = np.stack([x0, top, x1, tip, 0.6 * (r - 0.5), zero + CLUSTER_WIDE, one, one])
    both = np.concatenate([measured, curtain, cluster], axis=1).astype(F32)
    own = np.arange(both.shape[1])
    first, last = measured.shape[1], measured.shape[1] + curtain.shape[1]
    ribbon = (own >= first) & (own < last)
    bare, leafy = ~ribbon, own >= first  # the curtain is only leaves; the stalks have none
    # the leaves of a ribbon start where it does, those of the cluster just above the limb
    lead = np.where(own >= last, both[1] - CLUSTER_HEAD, both[1])
    return Strands(*both, bare, leafy, ribbon, lead.astype(F32))


def rows_of(s: Strands, first: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One entry per row of every strand, from `first` down: which strand and which row."""
    top = np.ceil(first)
    n = np.maximum((np.floor(s.tip) - top).astype(int) + 1, 0)
    which = np.repeat(np.arange(len(n)), n)
    k = np.arange(n.sum()) - (np.cumsum(n) - n)[which]
    return which, (top[which] + k).astype(np.intp)


def along(s: Strands, which: np.ndarray, y: np.ndarray) -> np.ndarray:
    """How far down its strand each row is, from 0 at the top to 1 at the tip."""
    return np.clip((y - s.top[which]) / np.maximum(s.tip - s.top, 1.0)[which], 0.0, 1.0)


def spine(s: Strands, which: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Sideways position of each strand's middle line at each of its rows."""
    u = along(s, which, y)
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


def skirt_edge(cols: np.ndarray, seed: int) -> np.ndarray:
    """Lowest row of the skirt's leaves in each column: a ragged edge along the measured line."""
    xs, rows = np.array(SKIRT, F32).T
    ragged = value2(cols * 0.8, cols * 0, seed + 75) + hash2(cols, 0, seed + 79) - 1.0
    return np.floor(np.interp(cols, xs, rows) + 2.0 * SKIRT_RAGGED * ragged + 0.5).astype(int)


def ribbon_spans(s: Strands, which: np.ndarray, y: np.ndarray, seed: int):
    """First and last column of each ribbon at each of its rows: solid, a few dots wide."""
    mid = spine(s, which, y, seed)
    narrowing = np.clip((y - s.top[which]) / TAIL_NARROWS, 0.0, 1.0)
    swell = 1.0 + 2.0 * RIBBON_SWELL * (value2(which * 3.1, y * 0.12, seed + 67) - 0.5)
    half = 0.5 * s.wide[which] * (1.0 - (1.0 - s.taper[which]) * narrowing) * swell
    half = np.maximum(half, 0.5)  # every ribbon keeps at least one column
    return np.ceil(mid - half).astype(int), np.floor(mid + half).astype(int)


def ribbon_cells(s: Strands, seed: int):
    """Every cell the ribbons cover: which strand, row and column; the tails break up."""
    which, y = rows_of(s, np.where(s.ribbon, s.top, s.tip + 1.0))
    left, right = ribbon_spans(s, which, y, seed)
    wide = right - left + 1
    k = np.repeat(np.arange(len(which)), wide)
    x = left[k] + np.arange(len(k)) - (np.cumsum(wide) - wide)[k]
    which, y = which[k], y[k]
    near = np.clip((s.tip[which] - y) / BEADS, 0.0, 1.0)  # 0 at the tip, 1 from BEADS rows up
    beads = value2(x * 0.7 + which * 5.1, y * 0.7, seed + 76) < 0.25 + 0.75 * near
    holes = TAIL_HOLES[0] + (TAIL_HOLES[1] - TAIL_HOLES[0]) * along(s, which, y)
    specks = hash2(x + which * 7, y, seed + 77) >= holes
    kept = (beads & specks) | (y <= SKIRT_ROW)  # only the tails break up
    return which[kept], y[kept], x[kept]


def curtain_dots(s: Strands, crown: np.ndarray, seed: int):
    """The curtain at rest: the skirt's cells and the ribbons', as one entry per leaf.

    Returns the strand whose ribbon covers each leaf (-1 for the skirt's own), its row and
    column, and the row at which the skirt ends in that column.
    """
    cols = np.arange(MASS_FROM, CURTAIN_END)
    lead = np.ceil(np.interp(cols, np.arange(len(crown)), crown) - MASS_ABOVE).astype(int)
    edge = skirt_edge(cols, seed)
    first = min(int(lead.min()), int(s.top[s.ribbon].min()))
    rows = np.arange(first, int(s.tip[s.ribbon].max()) + 2)[:, None]
    mass = (rows >= lead[None, :]) & (rows <= edge[None, :])
    near = np.clip(1.0 - (edge[None, :] - rows) / FRAY[1], 0.0, 1.0)  # 1 at the lower edge
    mass &= hash2(cols[None, :], rows, seed + 78) >= FRAY[0] * near  # the edge frays
    for a, b, row in SLITS:
        mass &= ~((cols >= a) & (cols <= b) & (rows >= row))
    owner = np.where(mass, -1, -2).astype(np.int16)  # -2: no leaf
    which, y, x = ribbon_cells(s, seed)
    inside = (x >= MASS_FROM) & (x < CURTAIN_END)
    owner[(y - first)[inside], (x - MASS_FROM)[inside]] = which[inside]
    yy, xx = np.nonzero(owner > -2)
    return owner[yy, xx].astype(int), yy + first, xx + MASS_FROM, edge[xx]


def strand_beads(y: np.ndarray, u: np.ndarray, which: np.ndarray, seed: int) -> np.ndarray:
    """Light and dark beads down each strand, from -1 to 1; there are more of them lower down."""
    period = 2.4 + 1.2 * hash2(which, 0, seed + 68)
    return np.sin(TAU * y / period + 6.0 * which) * np.clip(2.0 * u - 0.6, 0.0, 1.0)


def skirt_shade(x: np.ndarray, y: np.ndarray, u: np.ndarray, which: np.ndarray, seed: int):
    """How light each leaf of the curtain is: the measured light, and its strays from that."""
    streak = value2(x * STREAK_RATE[0], y * STREAK_RATE[1], seed + 63) - 0.5
    bead = strand_beads(y, u, which, seed) * (which >= 0)  # the skirt's own leaves hang loose
    own = hash2(np.floor(x), y, seed + 64) - 0.5
    shade = skirt_light(x, y) + STRAY[0] * streak + STRAY[1] * bead + STRAY[2] * own
    shade = spread_shade(shade, y)
    amount, light, floor = FLECK
    fleck = amount * (hash2(np.floor(x), y, seed + 87) - 0.5)
    return np.where(shade >= light, np.clip(shade + fleck, floor, 1.0), shade)


def spread_shade(shade: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spread the leaves' shades as widely as measured, keeping their order among their neighbours.

    Each measured row holds for the leaves around it, and gives way to the next over the rows
    between them.
    """
    rows = np.array([row for row, _ in SHADE_LEVELS], F32)
    out = np.zeros(len(shade), F32)
    for k, (_, levels) in enumerate(SHADE_LEVELS):
        weight = np.interp(y, rows, np.eye(len(rows))[k])
        member = weight > 0
        mapped = np.interp(rank(shade, member)[member], np.array(SHADE_AT) / 100.0, levels)
        out[member] += weight[member] * mapped
    return out


def cluster_shade(x: np.ndarray, y: np.ndarray, u: np.ndarray, which: np.ndarray, seed: int):
    """How light each leaf of the cluster is: the light where it hangs, blotches, beads, noise."""
    blotch = value2(x * CLUSTER_BLOTCH[0], y * CLUSTER_BLOTCH[1], seed + 63) - 0.5
    own = hash2(np.floor(x), np.floor((y + which) / 2.0), seed + 64) - 0.5  # pairs of rows
    beads = strand_beads(y, u, which, seed)
    shade = cluster_light(y) + CLUSTER_SHADE[0] * blotch + CLUSTER_SHADE[1] * beads
    shade = shade + CLUSTER_SHADE[2] * own
    return np.clip(0.5 + CLUSTER_CONTRAST * (shade - 0.5), 0.0, 1.0)


def leaf_tint(x: np.ndarray, y: np.ndarray, u: np.ndarray, shade: np.ndarray, seed: int):
    """Each leaf's own hue, off the colour ramp, and how much of the sky or lake shows through.

    Leaves in the dark stray less from the ramp; the tips of the strands let the background through.
    """
    cell = np.floor(x)
    tint = np.stack([hash2(cell, y, seed + 80 + c) - 0.5 for c in range(3)], axis=1)
    least, below = TINT_DARK
    tint = tint * (least + (1.0 - least) * np.clip(shade / below, 0.0, 1.0))[:, None]
    clear = np.clip((u - TIP_FROM) / (1.0 - TIP_FROM), 0.0, 1.0)
    clear = clear * TIP_CLEAR * (0.5 + hash2(cell, y, seed + 83))
    return tint.astype(F32), (1.0 - clear).astype(F32)


def veiled_leaves(
    x: np.ndarray, y: np.ndarray, shade: np.ndarray, across: np.ndarray, seed: int
) -> np.ndarray:
    """How much haze shows through each leaf, from 0 to 1.

    The darker the leaf, the likelier; so is a leaf far `across` from the middle of its tail.
    Only the curtain's leaves are veiled.
    """
    scale = np.interp(y, VEIL_ROWS, VEIL_SCALE)
    chance = VEIL[0] * np.clip(1.0 - shade / VEIL[1], 0.0, 1.0) * scale
    outer = np.clip(across - HALO[1], 0.0, 1.0)
    dice = hash2(np.floor(x), y, seed + 85)
    haze = np.maximum(VEIL[2] * (dice < chance), HALO[0] * (dice < outer))
    return (haze * (x < CURTAIN_END)).astype(F32)


def veil_colour(leaf: np.ndarray, veil: np.ndarray, turn: float) -> np.ndarray:
    """Each leaf's colour once the haze shows through it: in summer only, gone by autumn."""
    haze = np.array(HAZE, F32) / 255.0
    return leaf + (haze - leaf) * (veil * (1.0 - turn))[:, None]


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


def hang_curtain(s: Strands, crown: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """The leaves of the curtain: which ribbon holds each (-1: the skirt's own), where, how far
    down its strand it hangs (0 to 1), how far it swings and the row it swings about, how light
    it is, and how far across a tail it lies from the tail's middle (0 for all but a tail's)."""
    own, y, x, edge = curtain_dots(s, crown, seed)
    held = own >= 0
    k = np.maximum(own, 0)
    lead = np.interp(x, np.arange(len(crown)), crown) - MASS_ABOVE
    # the skirt is the upper half of the way down the curtain, the tails the lower half
    reach = np.where(held, s.tip[k], SKIRT_ROW + 2.0 * SKIRT_RAGGED)
    above = (y - lead) / np.maximum(SKIRT_ROW - lead, 1.0)
    below = 1.0 + (y - SKIRT_ROW) / np.maximum(reach - SKIRT_ROW, 1.0)
    u = 0.5 * np.where(y <= SKIRT_ROW, above, below)
    ease = np.clip((y - edge) / SWAY_EASE, 0.0, 1.0)  # below the skirt each strand swings alone
    gain = 1.0 + (s.swing[k] - 1.0) * ease * held
    shade = skirt_shade(x, y, u, own, seed)
    tail = held & (y > SKIRT_ROW)  # only the tails have outer dots
    across = np.abs(x - spine(s, k, y, seed)) * tail
    return {
        "which": own,
        "x": x,
        "y": y,
        "u": u,
        "gain": gain,
        "shade": shade,
        "across": across,
        "top": np.full(len(y), SWAY_FROM),
    }


def hang_cluster(s: Strands, seed: int) -> dict[str, np.ndarray]:
    """The leaves of the cluster: a loose band of them around each strand."""
    which, y = rows_of(s, np.where(s.leafy & ~s.ribbon, s.lead, s.tip + 1.0))
    u = (y - s.lead[which]) / np.maximum(s.tip - s.lead, 1.0)[which]
    which, y, u, x = leaf_band(s, which, y, u, seed)
    shade = cluster_shade(x, y, u, which, seed)
    return {
        "which": which,
        "x": x,
        "y": y,
        "u": u,
        "gain": np.ones(len(y)),
        "shade": shade,
        "across": np.zeros(len(y)),
        "top": s.top[which],
    }


def grow_strands(seed: int, crown: np.ndarray, lower: np.ndarray):
    """Every leaf of every strand: {"x", "y", "fall", ...}, how light it is, where it hangs from.

    Each leaf also says how far its strand swings (`gain`) and how much haze shows through it
    (`veil`). The last of the three results is the row each leaf hangs from, which the wind
    swings it about.
    """
    s = all_strands(seed, crown, lower)
    parts = [hang_curtain(s, crown, seed), hang_cluster(s, seed)]
    a = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    x, y, u = a["x"].astype(F32), a["y"], a["u"]
    shade = a["shade"].astype(F32)
    tint, alpha = leaf_tint(x, y, u, shade, seed)
    dots = {
        "x": x,
        "y": y,
        "fall": fall_order(x, y, u, seed),
        "tint": tint,
        "alpha": alpha,
        "veil": veiled_leaves(x, y, shade, a["across"], seed),
        "gain": a["gain"].astype(F32),
    }
    return dots, shade, a["top"].astype(F32)


def bare_strands(seed: int, crown: np.ndarray, lower: np.ndarray) -> dict[str, np.ndarray]:
    """The dots of the strands that stay bare, which show once the leaves are gone."""
    s = all_strands(seed, crown, lower)
    which, y = rows_of(s, s.top)
    keep = s.bare[which]
    which, y = which[keep], y[keep]
    x = spine(s, which, y, seed)
    # a strand is thicker near its limb: here and there a second dot beside the first
    u = along(s, which, y)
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


def sway(
    dots: dict[str, np.ndarray],
    top: np.ndarray,
    wind: float,
    reach: float | np.ndarray,
    span: float = SWAY_ROWS,
    power: float = 1.5,
) -> np.ndarray:
    """Column of each dot once the wind has swung its strand; the lower ends swing most."""
    depth = np.clip((dots["y"] - top) / span, 0.0, 1.0) ** power
    return np.floor(dots["x"] + reach * wind * depth + 0.5).astype(np.intp)
