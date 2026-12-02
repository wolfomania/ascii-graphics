"""Lakeside's far side: the sky, the hills behind the lake and the tree line along its far shore.

None of it moves, so each season's picture is painted once, when the scene is built, and a
frame only mixes the three by how far the year has turned (``season_mix``). Every number was
measured from the original. In every table the seasons come in the scene's order: summer
(spring looks the same), autumn, winter.
"""

from __future__ import annotations

import numpy as np

from ..cells import along, blobs

F32 = np.float32
SUMMER, AUTUMN, WINTER = range(3)
LOOP = 21.0  # seconds in one year, as in the scene

# fmt: off
# ---- the year, as (second, share) keyframes joined by straight lines ---------------
# The sky and hills turn more slowly than the water: autumn comes in over 1.7 s, winter
# over 2.7 s, and winter goes out again over 1.8 s.
TURN_AT = ((0.0, 0.0), (5.4, 0.0), (5.6, 0.07), (5.8, 0.17), (6.0, 0.31), (6.2, 0.55),
           (6.4, 0.69), (6.6, 0.86), (6.8, 0.94), (7.0, 0.98), (7.3, 1.0), (16.0, 1.0),
           (17.0, 0.0), (21.0, 0.0))
COLD_AT = ((0.0, 0.0), (12.2, 0.0), (12.4, 0.06), (12.7, 0.26), (13.0, 0.52), (13.3, 0.69),
           (13.6, 0.87), (14.2, 0.94), (15.0, 1.0), (19.2, 1.0), (19.4, 0.95), (19.6, 0.84),
           (19.8, 0.72), (20.0, 0.51), (20.2, 0.38), (20.4, 0.26), (20.6, 0.17), (20.8, 0.11),
           (21.0, 0.0))

# ---- sky -----------------------------------------------------------------------
# colours at the top edge, away from the sun and where the sky is brightest
SKY = (((147, 213, 181), (127, 155, 116), (214, 252, 227)),
       ((166, 205, 180), (124, 156, 131), (238, 249, 220)),
       ((169, 184, 206), (181, 193, 211), (213, 234, 250)))
SKY_GLOW = (25.0, 28.0, 70.0, 24.0)  # where the sky is brightest (x, row), and how far it reaches
SKY_TOP = 10.0  # rows over which the sky turns to its top-edge colour
SUN = (70.0, 35.0, 10.0, 6.0)  # warm patch where the light breaks through: x, row, reach, reach
SUN_GLOW = ((30, 17, 32), (34, 8, 2), (0, 0, 0))  # what it adds to the sky, by season

# ---- hills ---------------------------------------------------------------------
# top of the hills, as (x, row); above it the sky shows
RIDGE = ((0, 44), (14, 42), (30, 43), (40, 42), (47, 38), (52, 37), (77, 37), (78, 36),
         (92, 36), (100, 39), (112, 44), (135, 44))
# summer and autumn: brightness of the hillside down the rows, a lighter strip of it
# (x, row, reach across, reach down, brightness), then each colour channel as
# (slope, offset) against that brightness
HILL_ROWS = (37, 48, 56, 67)
HILL_LEVEL = ((121.3, 107.0, 94.2, 80.4), (116.1, 101.7, 94.9, 75.4))
HILL_STRIP = ((53.5, 61.0, 5.5, 20.0, 38.0), (53.5, 61.0, 5.5, 20.0, 29.7))
HILL_RAMP = (((1.119, -29.74), (1.046, 12.99), (0.836, 16.75)),
             ((1.546, -41.81), (0.819, 31.41), (0.636, 10.40)),
             ((0.934, -2.73), (0.950, 5.47), (1.116, -2.74)))
# winter: the hills are soft masses of cloud and snow, a brightness that falls with the
# rows plus light and dark patches (x, row, reach across, reach down, brightness)
MASS_ROWS = (36, 46, 56, 68)
MASS_LEVEL = (187.4, 174.3, 159.5, 134.4)
MASS_SPOTS = ((25.1, 44.5, 4.7, 18.7, 38.8), (108.1, 62.5, 9.7, 7.3, 45.0),
              (30.1, 63.5, 24.0, 7.5, 45.0), (81.3, 56.4, 3.8, 4.9, 28.8),
              (51.1, 51.9, 6.0, 21.3, 39.2), (89.4, 43.6, 6.1, 7.8, 36.2),
              (3.4, 45.6, 4.6, 3.6, 26.1), (87.7, 40.8, 5.9, 7.1, -44.7),
              (56.5, 49.3, 9.5, 19.2, -17.5), (47.5, 59.8, 5.7, 13.6, -44.6),
              (85.3, 64.5, 5.0, 3.0, 14.8), (15.9, 53.6, 5.5, 14.7, 41.0))

# ---- far shore -----------------------------------------------------------------
# first row of trees in each column, as a hex digit past row 60
TOPS = ("c989adcbbeb9caaabddedce9abcbbbca9abfcbbba9ccbacedbaacafabcaaa989989aaa98888887a7"
        "8888abdca998778887aa87898889a98988")
# colour down the rows, by channel: tree body, then haze thickening to the mist line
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
# ...and how much darker it is to the right: from the left of x = 10 to the right of x = 110
SHORE_SLOPE = ((-16.6, -17.0, -2.9), (-28.5, -18.4, -8.8), (-5.1, -3.0, -1.2))
SHORE_SPAN = (10.0, 110.0)
# snow caught in the winter trees, one hex number per row from SPECK_ROW: the bit for
# column x is bit 113 - x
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


def season_mix(t: float) -> np.ndarray:
    """Share of summer, autumn and winter in the sky and hills at second ``t``."""
    t %= LOOP
    cold = float(np.interp(t, *zip(*COLD_AT, strict=True)))
    autumn = float(np.interp(t, *zip(*TURN_AT, strict=True))) * (1.0 - cold)
    return np.array([1.0 - autumn - cold, autumn, cold], F32)


def grid(rows: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Column and row of every dot, as float32 (x, y)."""
    y, x = np.mgrid[0:rows, 0:width].astype(F32)
    return x, y


def tree_tops(width: int) -> np.ndarray:
    """Row of the first tree in each column; columns past the measured ones repeat the last."""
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


def sky_picture(season: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    top, far, glow = (np.array(c, F32) / 255 for c in SKY[season])
    gx, gy, rx, ry = SKY_GLOW
    lit = np.exp(-(((x - gx) / rx) ** 2) - ((y - gy) / ry) ** 2)[..., None]
    sky = far + (glow - far) * lit
    sky = sky + (top - sky) * np.clip(1.0 - y / SKY_TOP, 0.0, 1.0)[..., None]
    sx, sy, rx, ry = SUN
    spot = np.exp(-(((x - sx) / rx) ** 2) - ((y - sy) / ry) ** 2)[..., None]
    return sky + spot * np.array(SUN_GLOW[season], F32) / 255


def hill_picture(season: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    if season == WINTER:
        level = np.interp(y, MASS_ROWS, MASS_LEVEL).astype(F32) + blobs(x, y, MASS_SPOTS)
    else:
        level = np.interp(y, HILL_ROWS, HILL_LEVEL[season]).astype(F32)
        level = level + blobs(x, y, [HILL_STRIP[season]])
    slope, offset = (np.array(c, F32) for c in zip(*HILL_RAMP[season], strict=True))
    return (level[..., None] * slope + offset) / 255


def hill_stack(rows: int, width: int) -> np.ndarray:
    """(season, row, column, rgb): the sky, and the hills from the ridge down."""
    x, y = grid(rows, width)
    ridge = along(RIDGE, np.arange(width, dtype=F32))
    hill = np.clip(y - ridge[None, :] + 1.0, 0.0, 1.0)[..., None]
    pictures = [
        sky_picture(s, x, y) * (1.0 - hill) + hill_picture(s, x, y) * hill for s in range(3)
    ]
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
        self.hills = hill_stack(rows, width)
        self.shore = shore_stack(rows, width, self.trees)

    def sky_and_hills(self, mix: np.ndarray) -> np.ndarray:
        """The sky and hills for a mix of seasons (see ``season_mix``)."""
        return np.tensordot(mix, self.hills, axes=1)

    def paint_shore(self, img: np.ndarray, mix: np.ndarray) -> np.ndarray:
        """Draw the far trees and the haze over the rows above the water, in place."""
        rows = self.trees.shape[0]
        shore = np.tensordot(mix, self.shore, axes=1)
        img[:rows] = np.where(self.trees[..., None], shore, img[:rows])
        return img
