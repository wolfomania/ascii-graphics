"""The willow's strands: long thin curves that hang from the crown and the limbs.

The curtain on the left is a skirt of leaves, unbroken from the crown down to a ragged edge,
and below that edge the strands go on alone, as trails of leaves a dot or two wide with clear
gaps between them, dot by dot as measured in the original. Higher up the same strands show
through the skirt as its bright ribbons.
How light each leaf is comes from a map measured in the original, patch by patch, spread as
widely as the original's leaves are. Each strand is a curve x(y) with a slight bow. All of it
is built once, as lists of dots; a frame only swings the dots and paints the ones still on.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..cells import rank
from ..noise import hash2, value2
from .lakeside_leaves import flutter, flutter_rhythm
from .lakeside_maps import letters
from .lakeside_strand_maps import (
    STRANDS_FALL,
    STRANDS_FALL_FROM,
    STRANDS_RETURN,
    STRANDS_RETURN_FROM,
    STRANDS_ROW,
    STRANDS_SKY,
    STRANDS_SKY_FROM,
    STRANDS_SKY_ROW,
    STRANDS_WILT,
    TAIL_COVER,
    TAIL_MAP,
    TAIL_MAP_ROW,
)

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

# how the curtain hangs: a skirt of leaves, and trails that carry on below it
MASS_FROM = -8  # first column of the skirt; it reaches past the picture, for the wind to bring in
MASS_ABOVE = 3  # rows above the crown's edge at which the skirt starts, tucked under the crown
SKIRT_ROW = 83  # row at which the skirt ends, and the ribbons go on alone
SKIRT_RAGGED = 1.5  # how far, in rows, the skirt's lower edge strays up and down from its line
FRAY = (0.46, 5.0)  # share of its leaves the skirt loses at its lower edge, and over how many rows
RIBBON_SWELL = 0.3  # how much a ribbon swells and shrinks along its length
CORE_FROM = 62  # row from which the strands show as brighter cores within the skirt

# the colour of a leaf, as a shade from 0 (darkest) to 1 (lightest) along its colour ramp
# how far the curtain's leaves stray from the measured light: in streaks down the strands, in
# beads along the tails, and each leaf of its own
STRAY = (0.2, 0.1, 0.05)
STREAK_RATE = (0.6, 0.12)  # how fast the streaks change along a row and down a column
FLECK = (0.1, 0.35, 0.3)  # how much the lighter leaves differ dot by dot, from which shade up,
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
VEIL_ROWS = (50, 56, 69, 72, 77, 80, 83)  # rows at which that share is scaled...
VEIL_SCALE = (0.0, 1.0, 1.0, 0.1, 0.1, 1.2, 3.0)  # ...by these, steadily in between
HAZE = (140, 170, 142)  # what shows through a veiled leaf: its red, green and blue out of 255
# the leaves just under the crown's edge, on the left, lie in its shade: how many rows below the
# edge that holds fully and where it is gone, the columns over which it fades out towards the
# right, and how far those leaves stray from the colour ramp, out of 255, in summer and autumn
EDGE_DEPTH = (4.0, 14.0)
EDGE_COLS = (44.0, 50.0)
EDGE_TINT = ((-8, -11, -24), (33, -22, -6))
# leaves turn in the wind now and then, into the light or into shade, as the crown's do: how
# much lighter or darker, as a share of its own lightness, one turns at most in summer and in
# autumn, and how rarely
FLUTTER = (0.8, 0.55, 0.85)
# how much of the background shows through the leaves
TIP_CLEAR = 0.55  # at the tips of the strands
TIP_FROM = 0.8  # how far down a strand, as a share, its leaves start to let it through
AUTUMN_CLEAR = 0.45  # how much of all that is gone by autumn

# how the leaves swing
SWAY_FROM = 74.0  # row of the curtain from which it starts to swing...
SWAY_SPAN = 14.0  # ...and rows below that at which it swings furthest
SWAY_EASE = 12.0  # rows below the skirt over which each strand takes up its own swing

# how the leaves fall, and grow back in spring: each at its own moment, as measured
TICK = 0.1  # seconds between the frames that those moments were read from
SPRING_FROM = 17.0  # second of the year from which the leaves are on their way back
LEAF_LAST = 20.9  # the last second of the year at which a leaf grows back
FOOT = (60, 84)  # rows whose moments the leaves of the tails take, at random
TAIL_SHIFT = (-1.6, 0.3)  # seconds by which the tails' leaves wither earlier, and fall later
# share of the leaves gone at which the bare strands start to show, and at which they are plain
BARE_SHOWS = (0.1, 0.95)
# how a leaf withers before it falls: over how many seconds it turns tan, how far its colour
# moves towards the tan, how much of the leaf is still there to see when it has, and how much of
# its own lightness it keeps (the tan is as light as the leaf, but for its tint), and how much
# of the leaf's own stray from the colour ramp it keeps
WILT = (2.0, 0.85, 0.7, 0.55, 0.7)
SKY_WILT = 0.7  # seconds before the sky shows at its dot that a leaf turns tan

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
# the strands that the tails below the skirt hang from: (column, how far it swings, 1 being as
# far as the skirt's lower rows); a leaf of the measured tails swings as far as the two
# nearest of these do, the nearer counting for more
TAILS = (
    (2.5, 1.0), (9.0, 1.5), (13.5, 1.0), (19.0, 1.0), (22.0, 1.5),
    (30.5, 1.0), (35.5, 1.0), (36.5, 1.0), (43.5, 1.0), (47.0, 1.0),
)
# strands right of the swing hang from the low limb: (x at the limb, x at the tip, lowest row)
CLUSTER = (
    (99.5, 99.5, 50), (102.0, 102.0, 53), (104.5, 104.8, 58), (106.5, 106.3, 62),
    (108.5, 108.8, 60), (110.5, 110.3, 58), (112.5, 112.0, 53),
)
WILTED = (75, 42, 0)  # the tint of the tan that the leaves wither to: redder and greener than blue
# the leaves that grow back are olive at first and then ripen: how much of the colour below
# they show at first, how much less of it each second, and every FRESH_STEP seconds the colour
FRESH = (0.77, 0.53)
FRESH_STEP = 0.2
FRESH_COLOURS = (
    (127, 127, 150), (120, 113, 129), (116, 105, 112), (116, 105, 101), (117, 112, 98),
    (115, 113, 98),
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
)
# how light the cluster's leaves are, in percent, as measured: from row 43.5 on, every eight rows
CLUSTER_LIGHT_ROW = 43.5
CLUSTER_LIGHT = (60, 57, 51, 45)
# fmt: on


def decode(table: tuple[str, ...]) -> np.ndarray:
    """A map of letters as tenths of a second for every dot, -1 where the map has no leaf."""
    tenths = letters(tuple(row.replace(".", "0") for row in table))
    return np.where(np.array([[d != "." for d in row] for row in table]), tenths, -1.0)


def filled(tenths: np.ndarray) -> np.ndarray:
    """The map with a moment for every dot: where the original has no leaf, the mean of the
    moments around it, or around the nearest dots that have one."""
    h, w = tenths.shape
    for _ in range(max(h, w)):
        if (tenths >= 0).all():
            break
        pad = np.pad(tenths, 1, constant_values=-1.0)
        near = np.stack([pad[i : i + h, j : j + w] for i in range(3) for j in range(3)])
        known = near >= 0
        mean = (near * known).sum(axis=0) / np.maximum(known.sum(axis=0), 1)
        tenths = np.where((tenths < 0) & known.any(axis=0), mean, tenths)
    return tenths


def moments(
    x: np.ndarray, y: np.ndarray, tail: np.ndarray, table: tuple[str, ...], start: float, seed: int
) -> np.ndarray:
    """The second at which each leaf falls, or grows back, from a map of letters that counts
    the tenths of a second after ``start``.

    A leaf takes the moment of the dot of the map that it lies on. The tails hang below the
    map and the cluster lies beside it, so their leaves take the moment of a dot picked at
    random, from the foot of the curtain for a tail, from the same row for the cluster. A hash
    spreads the moments over the tenth of a second before them, the gap between the frames
    that they were read from.
    """
    tenths = filled(decode(table))
    high, wide = tenths.shape
    cell = np.floor(x)
    row = np.floor(y).astype(int)
    foot = FOOT[0] + (FOOT[1] - FOOT[0]) * hash2(cell, y, seed + 1)
    row = np.where(tail, foot.astype(int), row) - STRANDS_ROW
    col = np.floor(x + 0.5).astype(int)
    col = np.where(col >= wide, (wide * hash2(cell, y, seed + 2)).astype(int), col)
    when = tenths[np.clip(row, 0, high - 1), np.clip(col, 0, wide - 1)]
    return (start + (when - hash2(cell, y, seed)) * TICK).astype(F32)


def sky_from(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The second from which the original shows the sky at the dot of each leaf, for good: no
    strand holds a leaf there from then on. Infinite where it never does."""
    tenths = decode(STRANDS_SKY)
    high, wide = tenths.shape
    row = np.floor(y).astype(int) - STRANDS_SKY_ROW
    col = np.floor(x + 0.5).astype(int)
    inside = (row >= 0) & (row < high) & (col >= 0) & (col < wide)
    when = tenths[np.clip(row, 0, high - 1), np.clip(col, 0, wide - 1)]
    return np.where(inside & (when >= 0), STRANDS_SKY_FROM + when * TICK, np.inf).astype(F32)


def withering(dots: dict[str, np.ndarray], on: np.ndarray, second: float) -> np.ndarray:
    """How far each of the leaves `on` has withered, from 0 (fresh) to 1 (tan), each at its own
    moment; in spring the leaves that grow back are not withered."""
    if second > SPRING_FROM:
        return np.zeros(len(dots["wilts"][on]), F32)
    x = np.clip((second - dots["wilts"][on]) / WILT[0] + 0.5, 0.0, 1.0)
    return (x * x * (3.0 - 2.0 * x)).astype(F32)


def leaves_on(dots: dict[str, np.ndarray], second: float) -> np.ndarray:
    """Which leaves are on at this second of the year: each falls, and in spring grows back,
    at its own moment."""
    if second > SPRING_FROM:
        return second >= dots["returns"]
    return second < dots["falls"]


def bare_shown(dots: dict[str, np.ndarray], second: float) -> float:
    """How plainly the bare strands show: not at all under full leaf, fully once it is gone."""
    gone = 1.0 - float(leaves_on(dots, second).mean())  # they hide as the new leaves come
    return float(np.clip((gone - BARE_SHOWS[0]) / (BARE_SHOWS[1] - BARE_SHOWS[0]), 0.0, 1.0))


def gust(t: float) -> float:
    """How far the lowest rows of the curtain are blown at second ``t``, in dots."""
    ts, dots = np.array(GUST, F32).T
    return float(np.interp(t, ts, dots, period=YEAR))


def skirt_light(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """How light the curtain's leaves are at (x, y), from the measured patches: 0 to 1."""
    table = np.array([[int(d) for d in row] for row in SKIRT_LIGHT], F32) / 9.0
    col = np.clip(np.floor(x + 0.5).astype(int), 0, table.shape[1] - 1)
    row = np.clip((np.floor(y).astype(int) - SKIRT_LIGHT_ROW) // 2, 0, len(table) - 1)
    return table[row, col]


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
    bare: np.ndarray  # still there once the leaves are gone
    leafy: np.ndarray  # carries leaves
    ribbon: np.ndarray  # its leaves make a solid ribbon, not a loose band
    tail: np.ndarray  # a tail's anchor: nearby measured leaves swing as far as the two nearest do
    lead: np.ndarray  # first row of its leaves: the cluster's start above the limb


def all_strands(seed: int, crown: np.ndarray, lower: np.ndarray) -> Strands:
    """The measured bare strands, then the cores and tails of the curtain and the cluster.

    `crown` and `lower` are the row of the crown's edge and of the low limb in every column.
    """
    x0, top, x1, tip, bow = np.array(STALKS, F32).T
    one = np.ones_like(x0)
    measured = np.stack([x0, top, x1, tip, bow, one, one])
    cols = np.arange(len(crown))
    # the curtain: the cores through the skirt, then an anchor for each tail below it
    x, wide, lean = np.array(CORES, F32).T
    zero = x * 0
    lean_to_skirt = lean * (SKIRT_ROW - CORE_FROM) / 10.0
    top, tip = zero + CORE_FROM, zero + SKIRT_ROW
    cores = np.stack([x - lean_to_skirt, top, x, tip, zero, wide, zero + 1])
    x, swing = np.array(TAILS, F32).T
    row = x * 0 + SKIRT_ROW + 1
    tails = np.stack([x, row, x, row + 1, x * 0, x * 0 + 1, swing])
    curtain = np.concatenate([cores, tails], axis=1)
    # the cluster hangs from the underside of the low limb
    x0, x1, tip = np.array(CLUSTER, F32).T
    r = hash2(np.arange(len(x0)), 0, seed + 50)
    top = np.interp(x0, cols, lower) + 1.5
    tip = np.maximum(tip + 2.0 * (r - 0.5), top + 4.0)  # however low the limb hangs
    cluster = np.stack([x0, top, x1, tip, 0.6 * (r - 0.5), x0 * 0 + CLUSTER_WIDE, x0 * 0 + 1])
    both = np.concatenate([measured, curtain, cluster], axis=1).astype(F32)
    own = np.arange(both.shape[1])
    first, last = measured.shape[1], measured.shape[1] + curtain.shape[1]
    ribbon = (own >= first) & (own < first + cores.shape[1])
    tail = (own >= first + cores.shape[1]) & (own < last)
    bare, leafy = ~ribbon & ~tail, (own >= first) & ~tail  # the stalks carry no leaves
    # the leaves of a core start where it does, those of the cluster just above the limb
    lead = np.where(own >= last, both[1] - CLUSTER_HEAD, both[1])
    return Strands(*both, bare, leafy, ribbon, tail, lead.astype(F32))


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
    swell = 1.0 + 2.0 * RIBBON_SWELL * (value2(which * 3.1, y * 0.12, seed + 67) - 0.5)
    half = np.maximum(0.5 * s.wide[which] * swell, 0.5)  # every ribbon keeps a column
    return np.ceil(mid - half).astype(int), np.floor(mid + half).astype(int)


def ribbon_cells(s: Strands, seed: int):
    """Every cell the ribbons cover: which strand, row and column."""
    which, y = rows_of(s, np.where(s.ribbon, s.top, s.tip + 1.0))
    left, right = ribbon_spans(s, which, y, seed)
    wide = right - left + 1
    k = np.repeat(np.arange(len(which)), wide)
    x = left[k] + np.arange(len(k)) - (np.cumsum(wide) - wide)[k]
    return which[k], y[k], x


def tail_grid() -> tuple[np.ndarray, np.ndarray]:
    """The measured tails as grids from row TAIL_MAP_ROW and column 0: the shade of each leaf,
    and how much of its dot it covers, 0 where there is no leaf. Where it covers less than all,
    the background shows through."""
    shade = np.array([[0 if d == "." else int(d) for d in row] for row in TAIL_MAP], F32)
    cover = np.array([[0 if d == "." else int(d) for d in row] for row in TAIL_COVER], F32)
    return shade / 9.0, cover / 9.0


def curtain_dots(s: Strands, crown: np.ndarray, seed: int):
    """The curtain at rest: the skirt's cells, the cores' and the tails', one entry per leaf.

    Returns what holds each leaf (the strand whose core covers it, the tail strand nearest to
    it, or -1 for the skirt's own), its row and column, and the row at which the skirt ends in
    that column.
    """
    cols = np.arange(MASS_FROM, CURTAIN_END)
    lead = np.ceil(np.interp(cols, np.arange(len(crown)), crown) - MASS_ABOVE).astype(int)
    edge = np.minimum(skirt_edge(cols, seed), SKIRT_ROW)  # the tails take over below it
    first = min(int(lead.min()), int(s.top[s.ribbon].min()))
    last = max(int(s.tip[s.ribbon].max()), TAIL_MAP_ROW + len(TAIL_MAP) - 1)
    rows = np.arange(first, last + 2)[:, None]
    mass = (rows >= lead[None, :]) & (rows <= edge[None, :])
    near = np.clip(1.0 - (edge[None, :] - rows) / FRAY[1], 0.0, 1.0)  # 1 at the lower edge
    mass &= hash2(cols[None, :], rows, seed + 78) >= FRAY[0] * near  # the edge frays
    for a, b, row in SLITS:
        mass &= ~((cols >= a) & (cols <= b) & (rows >= row))
    owner = np.where(mass, -1, -2).astype(np.int16)  # -2: no leaf
    which, y, x = ribbon_cells(s, seed)
    inside = (x >= MASS_FROM) & (x < CURTAIN_END)
    owner[(y - first)[inside], (x - MASS_FROM)[inside]] = which[inside]
    tail_y, tail_x = np.nonzero(tail_grid()[1] > 0.0)
    anchors = np.flatnonzero(s.tail)
    nearest = anchors[np.argmin(np.abs(tail_x[:, None] - s.x0[anchors][None, :]), axis=1)]
    owner[tail_y + TAIL_MAP_ROW - first, tail_x - MASS_FROM] = nearest  # the tails win
    yy, xx = np.nonzero(owner != -2)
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


def veiled_leaves(x: np.ndarray, y: np.ndarray, shade: np.ndarray, seed: int) -> np.ndarray:
    """How much haze shows through each leaf, from 0 to 1.

    The darker the leaf, the likelier. Only the curtain's leaves are veiled.
    """
    scale = np.interp(y, VEIL_ROWS, VEIL_SCALE)
    chance = VEIL[0] * np.clip(1.0 - shade / VEIL[1], 0.0, 1.0) * scale
    haze = VEIL[2] * (hash2(np.floor(x), y, seed + 85) < chance)
    return (haze * (x < CURTAIN_END)).astype(F32)


def leaf_colour(
    leaf: np.ndarray, dots: dict[str, np.ndarray], on: np.ndarray, second: float, turn: float
) -> np.ndarray:
    """The colour of the leaves `on`, as they age, turned now and then in the wind."""
    aged = aged_colour(leaf, dots, on, second, turn)
    return aged * (1.0 + turning(dots, on, second, turn))[:, None]


def turning(dots: dict[str, np.ndarray], on: np.ndarray, second: float, turn: float) -> np.ndarray:
    """How far each of the leaves `on` has turned in the wind, as a share of its own lightness:
    above 0 into the light (lighter), below 0 into shade (darker)."""
    summer, autumn, rare = FLUTTER
    reach = summer + (autumn - summer) * turn
    return reach * flutter(dots["rhythm"][on].T, second / YEAR, rare)


def aged_colour(
    leaf: np.ndarray, dots: dict[str, np.ndarray], on: np.ndarray, second: float, turn: float
) -> np.ndarray:
    """The colour of the leaves `on` once those in the crown's shade are shifted, the haze shows
    through some, in summer only, gone by autumn, the leaves that wither are tan, and the
    leaves that have just grown back are olive, in spring only.
    """
    leaf = leaf + edge_tint(dots["edge"][on], turn)
    haze = np.array(HAZE, F32) / 255.0
    leaf = leaf + (haze - leaf) * (dots["veil"][on] * (1.0 - turn))[:, None]
    if second <= SPRING_FROM:
        tan = WILT[3] * leaf.mean(axis=1, keepdims=True) + np.array(WILTED, F32) / 255.0
        wilt = withering(dots, on, second)[:, None]
        stray = dots["tint"][on] * tint_scale(turn) * WILT[4]  # each leaf keeps its own hue
        return leaf + (np.clip(tan, 0.0, 1.0) - leaf) * WILT[1] * wilt + stray * wilt
    age = np.maximum(second - dots["returns"][on], 0.0)
    olive = np.array(FRESH_COLOURS, F32) / 255.0
    steps = FRESH_STEP * np.arange(len(olive))
    olive = np.stack([np.interp(age, steps, olive[:, c]) for c in range(3)], axis=1)
    return leaf + (olive - leaf) * np.clip(FRESH[0] - FRESH[1] * age, 0.0, 1.0)[:, None]


def edge_share(x: np.ndarray, y: np.ndarray, crown: np.ndarray) -> np.ndarray:
    """How far each leaf lies in the crown's shade, 0 to 1: all the way for the first rows
    below the crown's edge, less lower down, and less to the right of the dark edge."""
    depth = y - np.interp(x, np.arange(len(crown)), crown)
    below = np.clip((EDGE_DEPTH[1] - depth) / (EDGE_DEPTH[1] - EDGE_DEPTH[0]), 0.0, 1.0)
    aside = np.clip((EDGE_COLS[1] - x) / (EDGE_COLS[1] - EDGE_COLS[0]), 0.0, 1.0)
    return (below * aside).astype(F32)


def edge_tint(share: np.ndarray, turn: float) -> np.ndarray:
    """How far the leaves in the crown's shade are shifted from their colour: in summer, in
    autumn, and between."""
    summer, autumn = np.array(EDGE_TINT, F32) / 255.0
    return share[:, None] * (summer + (autumn - summer) * turn)


def tint_scale(turn: float) -> np.ndarray:
    """How far leaves stray from the colour ramp: in blue in summer, every way by autumn."""
    summer, autumn = np.array(TINT, F32)
    return summer + (autumn - summer) * turn


def opacity(dots: dict[str, np.ndarray], leaf: np.ndarray, second: float, turn: float):
    """How much of each of the leaves `leaf` shows: less of the background comes through once
    the leaves turn, but for the tails' leaves, which show as measured all year, and more
    once they wither.
    """
    alpha = dots["alpha"][leaf]
    shown = 1.0 - (1.0 - alpha) * (1.0 - AUTUMN_CLEAR * turn * dots["boost"][leaf])
    return shown * (1.0 - (1.0 - WILT[2]) * withering(dots, leaf, second))


def hang_curtain(s: Strands, crown: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """The leaves of the curtain: which strand holds each (-1: the skirt's own), where, how far
    down the curtain it hangs (0 to a half: the tails' leaves all hang at a half), how far it
    swings and the row it swings about, how light it is, whether it is one of a tail's, and how
    much of its dot it covers (all of it, but for the tails' leaves, which may let the
    background through)."""
    own, y, x, edge = curtain_dots(s, crown, seed)
    held = own >= 0
    k = np.maximum(own, 0)
    tail = held & s.tail[k]
    lead = np.interp(x, np.arange(len(crown)), crown) - MASS_ABOVE
    # the skirt is the upper half of the way down the curtain; the tails are as mapped
    u = np.where(tail, 0.5, 0.5 * (y - lead) / np.maximum(SKIRT_ROW - lead, 1.0))
    ease = np.clip((y - edge) / SWAY_EASE, 0.0, 1.0)  # below the skirt each tail swings alone
    anchors = np.flatnonzero(s.tail)  # a tail's leaves swing as far as the tails about it do
    drift = np.interp(x, s.x0[anchors], s.swing[anchors])
    shade = skirt_shade(x, y, u, own, seed)
    grid, cover = tail_grid()
    row, col = np.clip(y - TAIL_MAP_ROW, 0, len(grid) - 1), np.clip(x, 0, grid.shape[1] - 1)
    return {
        "which": own,
        "x": x,
        "y": y,
        "u": u,
        "gain": 1.0 + (np.where(tail, drift, s.swing[k]) - 1.0) * ease * held,
        "shade": np.where(tail, grid[row, col], shade),
        "tail": tail,
        "cover": np.where(tail, cover[row, col], 1.0),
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
        "tail": np.zeros(len(y), bool),
        "cover": np.ones(len(y)),
        "top": s.top[which],
    }


def grow_strands(seed: int, crown: np.ndarray, lower: np.ndarray):
    """Every leaf of every strand: {"x", "y", "falls", ...}, how light it is, where it hangs from.

    Each leaf also says how far its strand swings (`gain`), how much haze shows through it
    (`veil`), how far it lies in the crown's shade (`edge`) and how it turns in the wind
    (`rhythm`). The last of the three results is the row each leaf hangs from, which the wind
    swings it about.
    """
    s = all_strands(seed, crown, lower)
    parts = [hang_curtain(s, crown, seed), hang_cluster(s, seed)]
    a = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    x, y, u = a["x"].astype(F32), a["y"], a["u"]
    shade = a["shade"].astype(F32)
    tint, alpha = leaf_tint(x, y, u, shade, seed)
    alpha = (alpha * a["cover"]).astype(F32)
    wilts = moments(x, y, a["tail"], STRANDS_WILT, STRANDS_FALL_FROM, seed + 90)
    falls = moments(x, y, a["tail"], STRANDS_FALL, STRANDS_FALL_FROM, seed + 90)
    returns = moments(x, y, a["tail"], STRANDS_RETURN, STRANDS_RETURN_FROM, seed + 94)
    wilts = wilts + np.where(a["tail"], TAIL_SHIFT[0], 0.0).astype(F32)
    falls = falls + np.where(a["tail"], TAIL_SHIFT[1], 0.0).astype(F32)
    clear = sky_from(x, y)  # a leaf is gone by the time the sky shows at its dot
    wilts, falls = np.minimum(wilts, clear - SKY_WILT), np.minimum(falls, clear)
    dots = {
        "x": x,
        "y": y,
        "wilts": wilts,
        "falls": falls,
        "returns": np.minimum(returns, LEAF_LAST),
        "tint": tint,
        "alpha": alpha,
        "boost": (~a["tail"]).astype(F32),
        "veil": veiled_leaves(x, y, shade, seed) * ~a["tail"],  # the tails' map has its haze
        "edge": edge_share(x, y, crown),
        "rhythm": flutter_rhythm(x, y, seed + 98).T,  # one row of three numbers per leaf
        "gain": a["gain"].astype(F32),
    }
    return dots, shade, a["top"].astype(F32)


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
