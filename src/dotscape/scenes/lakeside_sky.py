"""The far side of the lake: the sky, the hills behind it and the tree line on its far shore.

Nothing here moves, except in spring, when the thaw spreads out from the horizon (``wave``).
Tables of seasons run summer (spring ends the same), autumn, winter.
"""

from __future__ import annotations

import numpy as np

from ..cells import along, blobs
from .lakeside_spring_horizon import WIDTH, ease, far_when
from .lakeside_spring_score import retime
from .lakeside_time import LOOP

F32 = np.float32
SUMMER, AUTUMN, WINTER = range(3)

# fmt: off
# ---- the year: (second, share) keyframes joined by straight lines ---------------------
# COLD_AT is the share of winter and TURN_AT the share of autumn in the rest, each from 0 to 1,
# in the sky, hills and far shore (``season_mix``).
TURN_AT = ((0.0, 0.0), (5.4, 0.0), (5.6, 0.07), (5.8, 0.17), (6.0, 0.31), (6.2, 0.55),
           (6.4, 0.69), (6.6, 0.86), (6.8, 0.94), (7.0, 0.98), (7.3, 1.0), (16.0, 1.0),
           (17.0, 0.0), (21.0, 0.0))
COLD_AT = ((0.0, 0.0), (12.2, 0.0), (12.4, 0.06), (12.7, 0.26), (13.0, 0.52), (13.3, 0.69),
           (13.6, 0.87), (14.2, 0.94), (15.0, 1.0), (19.2, 1.0), (19.4, 0.95), (19.6, 0.84),
           (19.8, 0.72), (20.0, 0.51), (20.2, 0.38), (20.4, 0.26), (20.6, 0.17), (20.8, 0.11),
           (20.95, 0.0))

# ---- sky ---------------------------------------------------------------------------
# keyframes (second, top-edge colour, colour away from the sun, colour where the sky is
# brightest, halo tint), joined by straight lines and wrapping at LOOP. Colours are (red, green,
# blue) out of 255. The halo tint is the light the sun's halo adds, negative where it takes
# light away. There are no keys between 9.5 s and 12 s: the sky stays mint behind the falling
# leaves
SKY = ((0.0, (145, 207, 172), (141, 162, 74), (215, 253, 232), (-9, -17, -44)),  # summer
       (5.5, (145, 207, 172), (141, 162, 74), (215, 253, 232), (-9, -17, -44)),
       (6.0, (150, 201, 170), (141, 149, 101), (222, 254, 228), (5, -20, -42)),
       (6.5, (166, 198, 171), (160, 149, 111), (233, 253, 227), (26, -22, -38)),  # autumn
       (8.25, (167, 198, 171), (159, 148, 111), (233, 252, 226), (26, -15, -35)),
       (8.5, (172, 203, 171), (161, 126, 94), (233, 259, 232), (28, -27, -49)),
       (9.0, (170, 201, 167), (153, 115, 81), (233, 262, 238), (25, -35, -59)),
       (9.5, (160, 200, 169), (145, 105, 71), (239, 260, 232), (13, -37, -56)),
       (12.0, (146, 195, 164), (136, 168, 139), (234, 242, 211), (6, 10, 5)),
       (12.5, (144, 193, 173), (140, 171, 151), (232, 245, 222), (2, 7, 10)),
       (13.0, (154, 172, 187), (143, 162, 166), (224, 244, 234), (1, 4, 12)),  # winter comes
       (13.5, (156, 171, 190), (153, 170, 176), (214, 235, 238), (2, 5, 10)),
       (14.0, (158, 173, 190), (160, 177, 185), (211, 232, 241), (1, 4, 7)),
       (14.5, (165, 181, 197), (166, 183, 193), (213, 232, 242), (0, 4, 7)),
       (15.0, (174, 186, 204), (174, 184, 198), (216, 235, 247), (-3, 1, 3)),
       (15.5, (178, 189, 207), (176, 185, 200), (219, 236, 249), (-4, 0, 2)),  # winter
       (19.25, (178, 189, 207), (176, 185, 200), (219, 236, 249), (-4, 0, 2)),
       (19.5, (174, 183, 200), (167, 174, 184), (217, 235, 242), (-3, 1, 3)),
       (19.75, (164, 173, 186), (151, 155, 161), (211, 228, 224), (2, 6, 7)),
       (20.0, (161, 169, 178), (140, 143, 142), (207, 224, 210), (6, 10, 11)),  # spring
       (20.25, (155, 173, 170), (129, 137, 122), (202, 222, 199), (12, 15, 17)),
       (20.5, (150, 194, 167), (109, 126, 85), (201, 230, 200), (15, 15, 14)),
       (20.75, (150, 204, 169), (119, 139, 86), (220, 254, 232), (-6, -10, -27)))
SKY_GLOW = (25.0, 28.0, 70.0, 24.0)  # brightest sky: centre (x, row), reach across, reach down
SKY_TOP = 10.0  # rows over which the sky turns to its top-edge colour
HALO = (22.0, 23.0, 14.0)  # the sun's halo behind the crown: middle (x, row) and reach
# warm patch where the light breaks through: centre (x, row), reach across, reach down
SUN = (70.0, 35.0, 10.0, 6.0)
SUN_GLOW = ((30, 17, 32), (34, 8, 2), (0, 0, 0))  # what it adds to the sky, by season

# ---- hills ---------------------------------------------------------------------
# top of the hills, as (x, row); above it the sky shows
RIDGE = ((0, 44), (14, 42), (30, 43), (40, 42), (47, 38), (52, 37), (77, 37), (78, 36),
         (92, 36), (100, 39), (112, 44), (135, 44))
# summer and autumn: the hillside's brightness at each of HILL_ROWS, and a lighter strip of it as
# (x, row, reach across, reach down, brightness). HILL_RAMP, for every season, gives each colour
# channel out of 255 as (slope, offset) against that brightness
HILL_ROWS = (37, 48, 56, 67)
HILL_LEVEL = ((121.3, 107.0, 94.2, 80.4), (116.1, 101.7, 94.9, 75.4))
HILL_STRIP = ((53.5, 61.0, 5.5, 20.0, 38.0), (53.5, 61.0, 5.5, 20.0, 29.7))
HILL_RAMP = (((1.119, -29.74), (1.046, 12.99), (0.836, 16.75)),
             ((1.546, -41.81), (0.819, 31.41), (0.636, 10.40)),
             ((0.934, -2.73), (0.950, 5.47), (1.116, -2.74)))
# winter: the hills' brightness at each of MASS_ROWS, plus light and dark patches as
# (x, row, reach across, reach down, brightness)
MASS_ROWS = (36, 46, 56, 68)
MASS_LEVEL = (187.4, 174.3, 159.5, 134.4)
MASS_SPOTS = ((25.1, 44.5, 4.7, 18.7, 38.8), (108.1, 62.5, 9.7, 7.3, 45.0),
              (30.1, 63.5, 24.0, 7.5, 45.0), (81.3, 56.4, 3.8, 4.9, 28.8),
              (51.1, 51.9, 6.0, 21.3, 39.2), (89.4, 43.6, 6.1, 7.8, 36.2),
              (3.4, 45.6, 4.6, 3.6, 26.1), (87.7, 40.8, 5.9, 7.1, -44.7),
              (56.5, 49.3, 9.5, 19.2, -17.5), (47.5, 59.8, 5.7, 13.6, -44.6),
              (85.3, 64.5, 5.0, 3.0, 14.8), (15.9, 53.6, 5.5, 14.7, 41.0))

# ---- far shore -----------------------------------------------------------------
# first row of trees in each column, as 60 plus a hex digit
TOPS = ("c989adcbbeb9caaabddedce9abcbbbca9abfcbbba9ccbacedbaacafabcaaa989989aaa98888887a7"
        "8888abdca998778887aa87898889a98988")
# per season and colour channel, out of 255, at each of SHORE_ROWS: tree body, then haze
# thickening to the mist line
SHORE_ROWS = (70, 73, 76, 78, 80, 82, 84, 85)
SHORE = ((((37, 38, 37, 52, 71, 95, 114, 129),
           (68, 64, 65, 84, 108, 132, 151, 159),
           (51, 48, 49, 66, 88, 110, 129, 139)),
          ((50, 48, 49, 69, 98, 125, 127, 129),
           (67, 64, 65, 79, 101, 124, 141, 146),
           (34, 32, 32, 45, 69, 84, 115, 127)),
          ((60, 52, 52, 66, 94, 115, 131, 127),
           (69, 60, 62, 78, 108, 129, 145, 142),
           (85, 77, 79, 96, 126, 144, 161, 157))))
# per season, the colour shift (red, green, blue) at the right end of SHORE_SPAN, and the opposite
# shift at its left end: negative values darken the shore towards the right
SHORE_SLOPE = ((-16.6, -17.0, -2.9), (-28.5, -18.4, -8.8), (-5.1, -3.0, -1.2))
SHORE_SPAN = (10.0, 110.0)  # columns of the left and right ends
# snow clumps in the winter trees: one hex number per row from SPECK_ROW; column x is bit 113 - x
SPECK_ROW = 68
SPECKS = ("00000000000000000020080010000", "000000000000000040054400a0050",
          "000000000000000400c1400103804", "00000000000000008200020240080",
          "0000800060000000a400100000002", "00412800002000002020200000200",
          "000006000100003c000a01008a040", "04001c00000004100e00000030420",
          "0050009010000002860000a004000", "00201040010041000480800200048",
          "00010000040001020200020040020", "11800002024008049208080000002",
          "2c003000000010208882012800006", "00204000400000482110204000001",
          "03000a05000000000002000009000", "02000500000000020000004000430")
SPECK_COLOUR = ((72, (148, 158, 175)), (78, (150, 161, 179)), (82, (159, 172, 188)))
# fmt: on
TURN_AT = retime(TURN_AT, "sky")
COLD_AT = retime(COLD_AT, "sky")
SKY = retime(SKY, "sky")


def season_mix(t: float) -> np.ndarray:
    """Shares of summer, autumn and winter in the sky, hills and far shore at second ``t``."""
    t %= LOOP
    cold = float(np.interp(t, *zip(*COLD_AT, strict=True)))
    autumn = float(np.interp(t, *zip(*TURN_AT, strict=True))) * (1.0 - cold)
    return np.array([1.0 - autumn - cold, autumn, cold], F32)


def grid(rows: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Column and row of every dot, as float32 (x, y)."""
    y, x = np.mgrid[0:rows, 0:width].astype(F32)
    return x, y


def tree_tops(width: int) -> np.ndarray:
    """Row of the first tree in each column.

    Columns past the measured ones repeat the last 14 measured rows in turn.
    """
    rows = [60.0 + int(c, 16) for c in TOPS]
    tail = rows[-14:]
    rows += [tail[i % len(tail)] for i in range(max(0, width - len(rows)))]
    return np.array(rows[:width], F32)


def speck_mask(rows: int, width: int) -> np.ndarray:
    """Dots of the far trees that carry a clump of snow in winter."""
    out = np.zeros((rows, width), bool)
    for i, word in enumerate(SPECKS[: max(0, rows - SPECK_ROW)]):
        bits = int(word, 16)
        for x in range(min(width, len(TOPS))):
            out[SPECK_ROW + i, x] = bool((bits >> (len(TOPS) - 1 - x)) & 1)
    return out


def sky_colours(t: float) -> np.ndarray:
    """(4, rgb): the sky's colour at the top edge, away from the sun and in its glow at ``t``,
    and the light the sun's halo adds."""
    times = [SKY[-1][0] - LOOP, *(k[0] for k in SKY), SKY[0][0] + LOOP]
    keys = np.array([k[1:] for k in (SKY[-1], *SKY, SKY[0])], F32) / 255  # (n, 4, 3)
    flat = keys.reshape(len(times), -1)
    now = [np.interp(t % LOOP, times, flat[:, k]) for k in range(flat.shape[1])]
    return np.array(now, F32).reshape(4, 3)


def sky_shape(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(row, column, 4): how much of each of ``sky_colours`` makes up each dot of the sky."""
    gx, gy, rx, ry = SKY_GLOW
    lit = np.exp(-(((x - gx) / rx) ** 2) - ((y - gy) / ry) ** 2)
    top = np.clip(1.0 - y / SKY_TOP, 0.0, 1.0)
    hx, hy, reach = HALO
    halo = np.exp(-(((x - hx) / reach) ** 2) - ((y - hy) / reach) ** 2)
    return np.stack([top, (1.0 - lit) * (1.0 - top), lit * (1.0 - top), halo], -1).astype(F32)


def sun_spot(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(row, column, 1): how much of the season's SUN_GLOW each dot of the sky takes."""
    sx, sy, rx, ry = SUN
    return np.exp(-(((x - sx) / rx) ** 2) - ((y - sy) / ry) ** 2)[..., None].astype(F32)


def hill_picture(season: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    if season == WINTER:
        level = np.interp(y, MASS_ROWS, MASS_LEVEL).astype(F32) + blobs(x, y, MASS_SPOTS)
    else:
        level = np.interp(y, HILL_ROWS, HILL_LEVEL[season]).astype(F32)
        level = level + blobs(x, y, [HILL_STRIP[season]])
    slope, offset = (np.array(c, F32) for c in zip(*HILL_RAMP[season], strict=True))
    return (level[..., None] * slope + offset) / 255


def hill_cover(rows: int, width: int) -> np.ndarray:
    """(row, column, 1): how much of each dot the hills cover, from the ridge down."""
    x, y = grid(rows, width)
    ridge = along(RIDGE, np.arange(width, dtype=F32))
    return np.clip(y - ridge[None, :] + 1.0, 0.0, 1.0)[..., None].astype(F32)


def hill_stack(rows: int, width: int) -> np.ndarray:
    """(season, row, column, rgb): the hills, painted over every dot; ``hill_cover`` says where
    they show."""
    x, y = grid(rows, width)
    pictures = [hill_picture(s, x, y) for s in range(3)]
    return np.clip(np.stack(pictures), 0.0, 1.0).astype(F32)


def shore_stack(rows: int, width: int, trees: np.ndarray) -> np.ndarray:
    """(season, row, column, rgb): tree line and haze; only the dots in ``trees`` are used."""
    x, y = grid(rows, width)
    lo, hi = SHORE_SPAN
    right = np.clip((x - lo) / (hi - lo) * 2.0 - 1.0, -1.0, 1.0)[..., None]
    rows_at = [r for r, _ in SPECK_COLOUR]
    snow = np.stack([np.interp(y, rows_at, [c[k] for _, c in SPECK_COLOUR]) for k in range(3)], -1)
    snow = snow.astype(F32) / 255
    clump = (speck_mask(rows, width) & trees)[..., None]
    pictures = []
    for season in range(3):
        body = np.stack([np.interp(y, SHORE_ROWS, SHORE[season][k]) for k in range(3)], axis=-1)
        picture = (body + right * np.array(SHORE_SLOPE[season])).astype(F32) / 255
        pictures.append(np.where(clump, snow, picture) if season == WINTER else picture)
    return np.clip(np.stack(pictures), 0.0, 1.0).astype(F32)


class FarSide:
    """The three seasons' sky, hills and far shore, ready to be mixed."""

    def __init__(self, rows: int, width: int) -> None:
        self.tops = tree_tops(width)
        self.trees = np.arange(rows, dtype=F32)[:, None] >= self.tops[None, :]
        x, y = grid(rows, width)
        self.shape, self.spot = sky_shape(x, y), sun_spot(x, y)
        self.cover = hill_cover(rows, width)
        self.hills = hill_stack(rows, width)
        self.shore = shore_stack(rows, width, self.trees)
        self.when = far_when(rows, width, 7)[..., None]

    def sky(self, t: float, mix: np.ndarray) -> np.ndarray:
        """The sky at second ``t``; the sun's warm patch follows the mix of seasons."""
        sun = np.asarray(mix, F32) @ (np.array(SUN_GLOW, F32) / 255)
        return self.shape @ sky_colours(t) + self.spot * sun

    def wave(self, t: float):
        """Share of summer in each dot of the far side while the thaw spreads, or None."""
        if not 20.0 <= t % LOOP < 27.0:
            return None
        return ease((t % LOOP - self.when) / WIDTH)

    def sky_and_hills(self, t: float, mix: np.ndarray) -> np.ndarray:
        """The sky at second ``t`` with the hills over it, for the season shares in ``mix``."""
        self.t = t
        w = self.wave(t)
        if w is not None:  # the thaw spreads out from the horizon
            winter, summer = sky_colours(20.0), sky_colours(0.0)
            glow = np.array(SUN_GLOW[0], F32) / 255
            sky = self.shape @ winter * (1.0 - w) + (self.shape @ summer + self.spot * glow) * w
            hills = self.hills[WINTER] * (1.0 - w) + self.hills[SUMMER] * w
            return np.clip(sky * (1.0 - self.cover) + hills * self.cover, 0.0, 1.0).astype(F32)
        hills = np.tensordot(mix, self.hills, axes=1)
        out = self.sky(t, mix) * (1.0 - self.cover) + hills * self.cover
        return np.clip(out, 0.0, 1.0).astype(F32)

    def paint_shore(self, img: np.ndarray, mix: np.ndarray) -> np.ndarray:
        """Draw the far trees and the haze over the rows above the water, in place."""
        rows = self.trees.shape[0]
        w = self.wave(self.t)
        if w is not None:
            shore = self.shore[WINTER] * (1.0 - w) + self.shore[SUMMER] * w
        else:
            shore = np.tensordot(mix, self.shore, axes=1)
        img[:rows] = np.where(self.trees[..., None], shore, img[:rows])
        return img
