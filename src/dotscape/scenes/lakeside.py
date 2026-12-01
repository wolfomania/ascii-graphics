"""lakeside: a willow leans over a lake, and a swing hangs from its low limb.

Summer, autumn and winter pass in 21 seconds, then the year starts again.
A recreation, made with the artist's permission, of a piece by @dwcminh.ascii:
every element sits where it does in the original, and the code is new.
Nothing is loaded from disk. Noise, curves and particles draw every dot, and
each is a pure function of time, so any frame can be drawn on its own.
"""

from __future__ import annotations

import math

import numpy as np

from ..cells import along, blobs, capsules, catmull, line, lookup, polygon, rank, splat
from ..draw import box_blur
from ..noise import fbm, hash2, value2
from . import lakeside_leaves as leaves
from .base import Look, Scene

F32 = np.float32
TAU = 2 * math.pi

W, H = 135, 162
LOOP = 21.0  # seconds in one year
SEASON = 7.0
NAMES = ("summer", "autumn", "winter")


def rgb(r: float, g: float, b: float) -> np.ndarray:
    return np.array([r, g, b], F32) / 255


def seasons(summer, autumn, winter) -> np.ndarray:
    """One colour per season; each frame mixes them by the weight of each season."""
    return np.stack([rgb(*summer), rgb(*autumn), rgb(*winter)])


def ramp(stops, v: np.ndarray) -> np.ndarray:
    """Colour along evenly spaced stops for values ``v`` in [0, 1]."""
    stops = np.asarray(stops, F32) / 255
    k = np.linspace(0.0, 1.0, len(stops))
    return np.stack([np.interp(v, k, stops[:, c]) for c in range(3)], axis=-1).astype(F32)


# fmt: off
# ---- the year, as looping (second, amount) keyframes ----------------------------
TURN = ((5.4, 0), (6.8, 1), (14.0, 1), (15.0, 0))  # leaves go from green to orange
COLD = ((12.6, 0), (13.6, 1), (19.3, 1), (20.4, 0))  # winter light and grey water
SNOW = ((13.2, 0), (15.0, 1), (19.4, 1), (20.6, 0))  # snow lying on the ground
FALLEN = ((9.0, 0), (12.6, 1), (14.6, 1), (15.2, 0))  # leaves lying in the grass
FLURRY = (12.9, 19.9)  # snow falls between these seconds
# the rest are joined by straight lines, not eased
# share of the leaves still on the willow, as measured in the original
FOLIAGE = ((9.6, 1.0), (10.1, 0.89), (11.0, 0.72), (12.0, 0.5), (12.8, 0.33), (13.7, 0.21),
           (14.3, 0.1), (15.3, 0.0), (19.0, 0.0), (19.4, 0.13), (19.8, 0.46), (20.2, 0.78),
           (20.6, 0.96), (20.9, 1.0))
# how far the shade under the tree reaches from its middle (1 = summer's outline)
SHADE = ((8.0, 1.2), (8.3, 0.84), (8.6, 0.63), (9.0, 0.56), (9.5, 0.5), (10.0, 0.43),
         (10.5, 0.35), (11.0, 0.28), (11.5, 0.21), (12.0, 0.13), (12.5, 0.04), (12.9, 0.02),
         (13.1, 0.0), (19.7, 0.0), (19.8, 0.25), (20.2, 0.3), (20.4, 0.43), (20.6, 0.54),
         (20.8, 0.82), (20.95, 1.2))  # how much of the meadow's shade is left (1 = all)
MELT = ((19.6, 20.0, 20.3, 20.6), (0.0, 0.75, 1.1, 3.0))  # spring thaw spreads from the shade
# when the shade leaves each 4x4 patch of the meadow (rows 121-164, columns 0-119) as the
# leaves fall: 0 = by 8.5 s, or never in shade ... 9 = at 13 s, the last to go
SHADE_ORDER = (
    "000000000000000000455543223300",
    "000000000000344457866654554323",
    "000000000004566777788777665333",
    "000000003456678888888887765402",
    "000000023345678888777776651000",
    "000000002346777887765555500000",
    "334300002456788887764331000000",
    "345520002356778776655210000000",
    "023540002344544666554420000000",
    "344000000000003345543333000000",
    "230000000000000135554334200000",
)
THAW_MIDDLE = (75.0, 126.0, 35.0, 18.0)  # where the snow melts first, and how it spreads
DRIFTS = ((118, 0.85), (140, 0.95), (145, 0.5), (150, 0.2), (155, 0.0), (162, 0.25))  # snow
# brightness by row, from blue shadow (0) to white (1)
# leaves in the air, second by second, as the original's caption counts them
ALOFT = ((0.25, 0), (0.75, 2), (1.75, 2), (2.0, 3), (2.25, 3), (2.5, 4), (3.0, 4), (3.25, 5),
         (3.5, 5), (3.75, 6), (6.0, 6), (6.5, 8), (7.0, 15), (7.5, 19), (8.0, 25), (9.0, 37),
         (9.5, 44), (9.75, 45), (10.0, 48), (10.25, 52), (10.5, 54), (10.75, 58), (11.0, 63),
         (11.25, 69), (11.5, 72), (12.0, 65), (12.5, 64), (12.75, 61), (13.25, 25), (14.25, 0))
# glints on the water, on average; each frame wobbles around this
GLINTS = ((0.0, 190), (1.0, 200), (2.0, 280), (3.0, 240), (4.0, 240), (4.75, 330), (5.25, 340),
          (5.75, 285), (6.25, 270), (6.75, 245), (7.25, 190), (7.75, 160), (8.25, 128),
          (8.75, 96), (9.25, 78), (9.75, 105), (10.25, 139), (10.75, 150), (11.25, 172),
          (11.75, 204), (12.25, 193), (12.75, 131), (13.0, 62), (13.25, 38), (13.5, 22),
          (13.75, 14), (19.25, 14), (19.5, 30), (19.75, 37), (20.0, 53), (20.25, 90),
          (20.5, 131), (20.75, 160))

# ---- where everything is, in dots, as measured in the original ------------------
TREETOPS = 69.8  # tops of the trees on the far shore
WATER = 86  # first row of open water
SHORE = ((0, 119.5), (61, 119.5), (65, 116.2), (135, 115.6))  # near shore: (x, row)
SUN = (69.0, 33.0)  # where the light breaks through the leaves
TRUNK = ((0, 119.5), (40, 119.0), (50, 117.3), (62, 116.0), (85, 115.0), (100, 114.2),
         (116, 113.0), (121, 111.5), (125, 108.5), (127, 105.0))  # (row, left edge)
ROOTS = 128  # first row below the trunk
CROWN = ((0, 44), (12, 40), (26, 37), (40, 40), (47, 45), (56, 45), (60, 37), (66, 34),
         (76, 34), (82, 37), (92, 40), (100, 44), (106, 42), (114, 38), (122, 37),
         (135, 37))  # lower edge of the crown of leaves: (x, row)
# sky holes, as (x, row, half width, half height, share of dots open)
GAPS = ((-0.8, 26.7, 13, 6.2, 1), (25.2, 17.7, 3, 3.1, 0.9), (28.8, 24.5, 4.2, 4, 1),
        (103.1, -0.4, 6.3, 3, 1), (93.4, 26, 2.8, 1.5, 0.7), (12.4, 28.4, 1.9, 2.7, 1))
LIGHT = ((20, 15, 9, 9, 1.48), (74, 28, 16, 17, 0.46), (43, 14, 12, 18, 1.14),
         (22, 29, 21, 7, 1.19), (118, 0, 20, 3, 0.36), (70, 18, 18, 5, 0.39), (96, 4, 11, 8, 0.81),
         (61, 35, 7, 8, 0.67), (6, 20, 9, 5, 0.66), (29, 19, 9, 10, 1.47))  # sunlit leaves
DARK = ((113, 12, 19, 10, 0.41), (27, 19, 19, 18, 2.01), (112, 27, 9, 9, 0.6),
        (60, 22, 16, 18, 0.85), (94, 8, 14, 9, 0.83), (39, 32, 11, 4, 0.41))  # deep shade
# the two limbs that arch left from the trunk: (x, y, half thickness)
UPPER = ((122, 25.5, 4.6), (117, 23.5, 4.4), (114, 21, 4.0), (108, 16.5, 3.4), (102, 13.5, 3.0),
         (96, 10.5, 2.8), (90, 8.5, 2.7), (84, 6.5, 2.7), (78, 5.0, 2.6), (72, 4.0, 2.4),
         (66, 4.0, 2.3), (60, 3.8, 2.2), (54, 3.0, 1.6), (48, 2.6, 1.6), (42, 3.0, 1.5),
         (36, 3.0, 1.5), (30, 3.0, 1.5), (24, 3.2, 1.6), (18, 4.0, 1.4), (12, 5.0, 1.4),
         (6, 5.0, 1.3), (0, 5.5, 1.1))
LOWER = ((122, 58, 4.6), (117, 55, 4.0), (114, 53, 3.5), (111, 50, 3.0), (108, 47, 2.8),
         (105, 44.5, 2.6), (102, 42.5, 2.5), (99, 41, 2.4), (96, 39, 2.2), (93, 37.5, 2.0),
         (90, 35.8, 2.0), (86, 34.6, 1.9), (81, 33.5, 1.8), (75, 32.2, 1.8), (69, 32, 1.6),
         (63, 31.8, 1.6), (57, 31.8, 1.5), (51, 32.2, 1.4), (45, 32.8, 1.3), (39, 34, 1.3),
         (33, 35, 1.2), (27, 36.6, 1.2), (21, 38.5, 1.1), (15, 40.5, 1.1), (9, 43.5, 1.0),
         (4, 46.5, 1.0), (0, 49.5, 0.9))
# thin branchlets, each a line through (x, y) points
TWIGS = (((3, 4.5), (3, 1)), ((12, 6), (8, 10), (2, 16)), ((27, 5), (22, 10), (21, 17)),
         ((45.5, 4), (45.5, 16)), ((61, 8), (58.5, 17), (56, 23), (59.5, 30)),
         ((55, 26), (52, 21)), ((84, 10), (84, 22)), ((91.5, 11), (91.5, 24)),
         ((98, 17), (95.5, 22)), ((82, 21.5), (88, 22.5), (96, 22)),
         ((85, 23), (80, 25.5), (75, 30.5)), ((86, 23), (83, 27), (87, 31)),
         ((93, 23), (89, 27)), ((108.5, 12), (110.5, 5), (111.5, 0)),
         ((112.5, 24), (108, 33), (105, 38)), ((100, 44), (100, 50)),
         ((38, 33), (36, 41), (33, 48), (31, 62)))
# bare willow strands, seen once the leaves are gone: (x, lowest row); each one hangs
# from the limb above it
FRONDS = ((2, 70), (5.5, 86), (9.5, 84), (12, 92), (15.5, 100), (19.5, 80), (25, 70), (28, 76),
          (31.5, 88), (37, 72), (41, 78), (45, 84), (46.5, 70), (50, 66), (54.5, 58),
          (58.5, 40), (62, 37), (79.5, 35), (85, 36), (89, 38), (97.5, 40), (102, 22),
          (106, 56), (110, 42), (113.5, 62))
# willow strands in leaf, left of the swing: (first column, last column, lowest row)
BUNDLES = ((0, 4, 86), (5, 11, 86), (11, 14, 102), (14, 17, 86), (18, 21, 98), (21, 24, 81),
           (24, 29, 88), (29, 36, 96), (36, 38, 84), (38, 48, 87), (48, 50, 75), (50, 54, 81),
           (54, 57, 70))
CLUSTER = ((87, 48), (92, 48), (95, 47), (98, 49), (101, 52), (104, 58), (106, 61), (108, 60),
           (110, 56), (112, 51), (115, 46))  # strands right of the swing: (x, lowest row)
SUNLIT = (  # patches of sun on the meadow
    ((0, 120), (74, 120), (49, 125), (43, 130), (31, 135), (29, 146), (24, 149), (16, 148),
     (8, 146), (0, 146)),
    ((12, 157), (22, 155), (45, 156), (62, 158), (64, 162), (10, 162)),
    ((110, 134), (123, 134), (127, 140), (124, 146), (119, 148), (124, 152), (121, 162),
     (102, 162), (99, 153), (93, 149), (103, 145), (107, 139)),
)
# shafts of sunlight below the leaves: where each starts (x, row), its slope in columns
# per row, its half width and how much light it adds
SHAFTS = ((72, 40, 0.51, 3.5, 0.13), (66, 40, -0.15, 3.0, 0.1), (70, 40, 0.16, 2.5, 0.05),
          (71, 40, 0.7, 2.5, 0.05), (66, 40, -0.5, 2.5, 0.04))
GLARE = (45.0, 102.5, 11.0, 3.4)  # the sun on the lake: centre and radii of its core
ROPES = ((70.5, 34.5), (93.5, 39.5))  # where the ropes are tied to the low limb
SEAT = (81.5, 112, 13.5)  # seat centre at rest (column, row) and half its length
SWING = (3.7, 4.2)  # largest angle in degrees, and seconds per swing
LEAPS = ((1.5, 49, 107, 68, 106, 17), (9.3, 18, 110, 35, 109, 15))  # fish: t, x0, y0, x1, y1, h
LEAP = 0.88  # seconds a fish spends in the air
FLIGHT = ((0.75, 24, 142), (1.0, 27, 140.5), (1.4, 33, 139.5), (1.8, 38, 135.5), (2.0, 42, 132),
          (2.2, 47, 129.5), (2.4, 54, 129.5), (2.6, 61, 131.5), (2.8, 69, 134.5),
          (3.0, 76, 134.5), (3.2, 83, 133.5), (3.4, 89, 134.5), (3.6, 94, 137.5),
          (3.8, 98, 141.5), (4.0, 101, 144.5), (4.3, 104, 144), (4.6, 109, 140.5),
          (4.8, 113, 139), (5.3, 127, 139), (5.5, 134, 137), (5.65, 138, 136))  # butterfly
LEAF_SLOTS = 80
FLAKES = 81
TEXTURE = ((-1.0, 1 / 3), (1.0, -1 / 3))  # a 2x2 pattern that lightens and darkens the dots
GRAIN = 0.075  # ...by up to this much


# ---- colours, sampled from the original -----------------------------------------
SKY = seasons((205, 236, 200), (221, 232, 210), (206, 223, 237))
SKY_HIGH = seasons((168, 224, 188), (176, 204, 195), (178, 190, 208))  # ...at the top edge
HILL = seasons((118, 150, 116), (172, 132, 82), (186, 198, 214))  # far hillside at the top
HILL_FOOT = seasons((62, 98, 86), (75, 95, 60), (140, 153, 172))  # ...and where it ends
PINES = seasons((26, 55, 48), (34, 58, 30), (52, 61, 79))  # trees on the far shore
PINES_LIT = seasons((66, 100, 64), (150, 96, 42), (150, 160, 178))
MIST = seasons((132, 161, 154), (127, 157, 143), (134, 150, 165))
DEEP = seasons((70, 120, 115), (69, 110, 100), (90, 106, 124))  # water by the far shore
OPEN = seasons((84, 162, 160), (60, 136, 139), (104, 119, 137))  # open water
NEAR = seasons((42, 105, 112), (36, 95, 105), (38, 50, 74))  # water by the near shore
SHINE = seasons((229, 248, 233), (190, 228, 208), (150, 165, 185))  # the sun on the water
GLINT = rgb(235, 252, 240)
BANK = seasons((182, 216, 88), (226, 205, 88), (205, 190, 110))
LEAVES = {"summer": ((10, 26, 10), (26, 48, 20), (48, 75, 29), (74, 105, 36), (114, 145, 50),
                     (188, 222, 106)),
          "autumn": ((39, 19, 9), (76, 29, 13), (121, 47, 20), (174, 70, 25), (229, 114, 47),
                     (255, 198, 106))}
STRANDS = {"summer": ((49, 78, 47), (107, 138, 67), (138, 167, 74), (171, 197, 90),
                      (234, 249, 118)),
           "autumn": ((140, 72, 28), (187, 115, 47), (232, 133, 47), (246, 161, 62),
                      (255, 215, 101))}
MEADOW = {"summer": ((22, 44, 19), (34, 58, 26), (45, 70, 34), (117, 145, 45), (195, 225, 83)),
          "autumn": ((36, 40, 18), (47, 51, 23), (62, 66, 30), (145, 137, 56), (244, 220, 91)),
          "fallen": ((70, 44, 16), (110, 66, 20), (150, 92, 28), (214, 150, 52),
                     (250, 214, 96))}
SNOWFIELD = ((175, 189, 221), (204, 218, 241), (224, 239, 252), (244, 250, 253), (249, 253, 254))
BARK = ((10, 11, 6), (14, 12, 8), (18, 14, 10), (26, 20, 16), (50, 35, 24))
WOOD = rgb(38, 30, 24)
FROND = rgb(112, 104, 84)
ROPE = rgb(206, 192, 150)
PLANK = (rgb(186, 178, 138), rgb(122, 117, 99), rgb(72, 78, 64))  # top, face, underside
SNOWY = rgb(236, 243, 250)
SNOW_BANK = rgb(150, 165, 182)  # snow on the grass along the shore, in the water's shadow
FISH = rgb(26, 44, 48)
SHADOW = rgb(8, 20, 6)
GREEN_LEAF = np.stack([rgb(150, 186, 70), rgb(196, 222, 98), rgb(122, 160, 58)])
GOLD_LEAF = np.stack([rgb(232, 112, 36), rgb(250, 170, 60), rgb(206, 170, 110)])
WINGS = rgb(246, 242, 224)
RAY = rgb(255, 246, 205)
# fmt: on


def keyed(t: float, keys) -> float:
    """A looping track: eased between (second, value) keyframes, wrapping at LOOP."""
    t %= LOOP
    pts = [(keys[-1][0] - LOOP, keys[-1][1]), *keys, (keys[0][0] + LOOP, keys[0][1])]
    for (t0, v0), (t1, v1) in zip(pts, pts[1:], strict=False):
        if t0 <= t <= t1:
            u = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
            return float(v0 + (v1 - v0) * u * u * (3 - 2 * u))
    return float(keys[0][1])


def curve(t, keys):
    """A looping track drawn with straight lines between (second, value) keyframes."""
    ts = [keys[-1][0] - LOOP, *(k[0] for k in keys), keys[0][0] + LOOP]
    vs = [keys[-1][1], *(k[1] for k in keys), keys[0][1]]
    return np.interp(np.asarray(t) % LOOP, ts, vs)


def turns(t: float, n: float) -> float:
    # an angle that makes exactly n turns per year, so the loop has no seam
    return n * TAU * (t % LOOP) / LOOP


def season_of(t: float) -> str:
    # each season's label holds for 7 s; summer starts a second before the loop
    return NAMES[int(((t + 1.0) % LOOP) // SEASON)]


def swing_angle(t: float) -> float:
    """Swing angle in degrees: five full swings per year."""
    peak, period = SWING
    return peak * math.sin(TAU * (t % LOOP) / period)


class Lakeside(Scene):
    name = "lakeside"
    width, height = W, H
    look = Look(
        pitch=720 / 135,
        inner=0.36,
        outer=0.64,
        gap=0.42,
        haze=0.0,
        bloom=0.3,
        dither=0.0,
        handle="@dwcminh.ascii",
    )

    def __init__(self, seed: int = 7) -> None:
        super().__init__(seed)
        self.YY, self.XX = np.mgrid[0:H, 0:W].astype(F32)
        x, y = self.XX, self.YY
        col = np.arange(W, dtype=F32)
        self.shore = along(SHORE, col)
        self.trunk_x = along(TRUNK, np.arange(H))
        self.trunk = (x >= self.trunk_x[:, None] - 0.5) & (y < ROOTS)
        jag = hash2(col, col * 0 + 1, seed + 1)
        self.tops = TREETOPS + 2.2 * (value2(col * 0.45, col * 0, seed + 2) - 0.5) + 1.4 * jag
        self.water = (y >= WATER) & (y < self.shore[None, :]) & ~self.trunk
        self.land = (y >= self.shore[None, :]) & ~self.trunk
        # a few tables of fixed random numbers, one value per dot or per particle
        self.r1 = hash2(x, y, seed + 3)
        self.r2 = hash2(x, y, seed + 4)
        self.rand = hash2(np.arange(256)[None, :], np.arange(16)[:, None], seed + 5)
        self.grain = fbm(x * 0.3, y * 0.6, seed + 6)
        self.crown, self.crown_shade, self.opening = self.grow_crown()
        self.strands, self.strand_shade, self.strand_top = self.hang_strands()
        self.limbs, self.twigs = self.grow_wood()
        self.frond = self.bare_fronds()
        self.sunlit = self.dapple()
        self.ground_fields()
        self.shine = self.water * (
            0.9 * np.exp(-(((x - GLARE[0]) / GLARE[2]) ** 2) - ((y - GLARE[1]) / GLARE[3]) ** 2)
            + 0.45 * np.exp(-(((x - GLARE[0]) / 20) ** 2) - ((y - GLARE[1] + 3) / 8.0) ** 2)
        )
        self.glints = self.glint_cells()
        self.leaf_on = self.leaf_start_times()
        pattern = np.array(TEXTURE, F32)[np.arange(H)[:, None] % 2, np.arange(W)[None, :] % 2]
        self.texture = (1.0 + GRAIN * pattern)[..., None]

    @property
    def loop(self) -> float:
        return LOOP

    # ---- fixed shapes, worked out once -----------------------------------------
    def grow_crown(self):
        x, y, s = self.XX, self.YY, self.seed
        opening = leaves.sky_holes(x, y, GAPS, s + 110)  # the sky shows through ragged holes
        crown = leaves.crown_mask(x, y, along(CROWN, x[0])[None, :], opening, s + 120)
        # broad light and dark zones, bent so that no spot shows as a disc, under leaf clumps
        bend = 4.0 * (value2(x * 0.08, y * 0.1, s + 130) - 0.5)
        zones = blobs(x + bend, y + 0.6 * bend, LIGHT) - blobs(x + bend, y + 0.6 * bend, DARK)
        shade = zones + 0.16 * leaves.leaf_texture(x, y, crown, s + 140)
        # the order in which dots lose their leaf; ``front`` says which hide the wood behind
        self.fall = leaves.fall_order(x, y, crown, s + 150)
        self.front = leaves.fall_order(x, y, np.ones(x.shape, bool), s + 160)
        return crown, leaves.shade_of(rank(shade, crown)), opening

    def grow_wood(self) -> tuple[np.ndarray, np.ndarray]:
        x, y = self.XX, self.YY
        limbs = np.maximum(capsules(x, y, UPPER), capsules(x, y, LOWER))
        twigs = [capsules(x, y, [(px, py, 0.42) for px, py in pts]) for pts in TWIGS]
        return limbs, np.maximum.reduce(twigs)

    def hang_strands(self):
        x, y, s = self.XX, self.YY, self.seed
        col = x[0]
        bottom = np.full(W, -1.0, F32)
        for x0, x1, low in BUNDLES:
            cols = np.arange(x0, x1)
            bottom[cols] = low - 7.0 * hash2(cols, cols * 0 + 2, s + 11) ** 2
        top = along(CROWN, col) - 4.0
        lower = along([p[:2] for p in LOWER], col)
        for cx, low in CLUSTER:
            bottom[cx] = max(bottom[cx], low)
        cluster = (col >= 86) & (bottom > 0)
        top[cluster] = lower[cluster] + 1.0
        bottom = np.where(
            (col >= 95) & (col <= 115) & (bottom < 0),
            along(CLUSTER, col) - 3 * hash2(col, col * 0 + 3, s + 12),
            bottom,
        )
        drop = (y - top[None, :]) / np.maximum(bottom - top, 1.0)[None, :]
        hanging = (y >= top[None, :]) & (y <= bottom[None, :])
        streak = value2(x * 0.9, y * 0.12, s + 13)  # long vertical runs of leaves
        clumps = value2(x * 0.8, y * 0.5, s + 14)
        dense = (y < 66) & (col[None, :] < 57)  # the curtain is solid at the top
        keep = np.where(dense, clumps > 0.18, (streak > 0.26 + 0.25 * drop) & (clumps > 0.15))
        strands = hanging & keep
        # strands are shaded where they leave the leaves, and catch the sun lower down
        shade = 0.6 * streak + 0.4 * value2(x * 1.3, y * 0.7, s + 15) + 0.3 * drop
        shade -= 0.5 * np.clip((top[None, :] + 12.0 - y) / 8.0, 0.0, 1.0) * (x < 57)
        shade += 0.25 * np.exp(-(((x - 8) / 10) ** 2) - ((y - 65) / 15) ** 2)
        return strands, rank(shade, strands), top

    def bare_fronds(self) -> dict[str, np.ndarray]:
        # every point of every bare strand, with how far down its strand it hangs
        lower = along([p[:2] for p in LOWER], np.arange(W))
        upper = along([p[:2] for p in UPPER], np.arange(W))
        xs, ys, depth, tone = [], [], [], []
        for k, (fx, low) in enumerate(FRONDS):
            limb = lower if fx < 70 else upper
            top = float(np.interp(fx, np.arange(W), limb)) + 1.0
            rows = np.arange(math.ceil(top), int(low) + 1, dtype=F32)
            drop = (rows - top) / max(low - top, 1.0)
            xs.append(fx + 0.25 * np.sin(0.35 * rows + k))
            ys.append(rows)
            depth.append(drop**1.5 * (low - top) / 40.0)
            tone.append(0.75 + 0.45 * value2(rows * 0.4, rows * 0 + k * 7.0, self.seed + 22))
        cat = np.concatenate
        return {"x": cat(xs), "y": cat(ys).astype(np.intp), "depth": cat(depth), "tone": cat(tone)}

    def dapple(self) -> np.ndarray:
        x, y, s = self.XX, self.YY, self.seed
        lit = np.zeros(x.shape, bool)
        for pts in SUNLIT:
            lit |= polygon(x, y, pts)
        # ragged, soft edges, and flecks of light that reach the shade through the leaves
        soft = box_blur(lit.astype(F32), 2) + 0.45 * (fbm(x * 0.35, y * 0.6, s + 16) - 0.5)
        flecks = np.clip((fbm(x * 0.3, y * 0.6, s + 17) - 0.6) * 3.0, 0.0, 0.5)
        return np.clip(np.maximum(soft, flecks), 0.0, 1.0)

    def glint_cells(self) -> dict[str, np.ndarray]:
        # every dot of water twinkles a whole number of times a year, so the loop is seamless
        ys, xs = np.nonzero(self.water)
        x, y = xs.astype(F32), ys.astype(F32)
        near_sun = np.exp(-(((x - 45) / 26) ** 2) - ((y - 104) / 7.5) ** 2)
        return {
            "x": xs,
            "y": ys,
            "rate": TAU * np.floor(10 + 21 * self.r2[ys, xs]) / LOOP,
            "phase": TAU * self.r1[ys, xs],
            "weight": (0.25 + 1.2 * near_sun + 0.3 * self.r1[ys, xs] * self.r2[ys, xs]).astype(F32),
        }

    def ground_fields(self) -> None:
        """Fixed fields that order how shade, snow and thaw spread over the meadow."""
        x, y, s = self.XX, self.YY, self.seed
        wobble = 0.45 * (fbm(x * 0.2, y * 0.4, s + 41) - 0.5)
        # the order in which the shade leaves the grass, with ragged edges: 0 is the last
        # dot to lose its shade in autumn, and the first to get it back in spring
        table = np.array([[int(c) for c in row] for row in SHADE_ORDER], F32)
        order = lookup(table, (x - 1.5) / 4, (y - 122.5) / 4)
        order += 2.0 * (fbm(x * 0.6, y * 0.9, s + 47) - 0.5) + 0.3 * (self.r1 - 0.5)
        self.core = 1.0 - rank(order, self.land)
        # the thaw starts a little nearer the water, and at the bottom edge too
        tx, ty, trx, try_ = THAW_MIDDLE
        centre = np.hypot((x - tx) / trx, (y - ty) / try_) + wobble
        self.thaw = np.maximum(np.minimum(centre, (H - y) / 23.0 + wobble), 0.001)
        # snow settles in drifts, the rows by the water first
        drift = 0.6 * fbm(x * 0.12, y * 0.25, s + 42) + 0.25 * (y - 118) / 44 + 0.15 * self.r1
        self.arrival = rank(drift, (y >= self.shore[None, :] - 4) & ~self.trunk)
        offset = 3.0 * hash2(x[0], x[0] * 0 + 5, s + 43)[None, :]
        stroke = hash2(x, np.floor(y / 3.0 + offset), s + 44)
        tip = 0.5 - (y / 3.0 + offset) % 1.0  # each blade is lighter towards its tip
        self.blades = 0.3 * (stroke - 0.5) + 0.14 * tip  # short upright blades of grass
        rows, levels = zip(*DRIFTS, strict=True)
        level = np.interp(y, rows, levels) + 0.2 * (self.grain - 0.5)
        self.snowfield = ramp(SNOWFIELD, np.clip(level, 0.0, 1.0))

    def snow_cover(self, t: float) -> np.ndarray | None:
        """Where snow lies at ``t``; None when the ground is bare."""
        t %= LOOP
        if SNOW[0][0] <= t < 17.0:
            return self.arrival < keyed(t, SNOW)
        if 17.0 <= t < MELT[0][-1]:
            return self.thaw > np.interp(t, *MELT)
        return None

    def leaf_start_times(self) -> np.ndarray:
        # leaf k first lets go when the count of leaves in the air passes k
        ts = np.arange(0.0, LOOP, 0.005)
        counts = np.floor(curve(ts, ALOFT) + 0.5)
        starts = np.full(LEAF_SLOTS, LOOP, F32)
        for k in range(LEAF_SLOTS):
            on = np.nonzero(counts > k)[0]
            if len(on):
                starts[k] = ts[on[0]]
        return starts

    # ---- one frame -------------------------------------------------------------
    def draw(self, t: float) -> np.ndarray:
        cold = keyed(t, COLD)
        autumn = keyed(t, TURN) * (1.0 - cold)
        self.weights = np.array([1.0 - autumn - cold, autumn, cold], F32)
        self.stats = {
            "season": season_of(t),
            "sparkles": 0,
            "leaves": 0,
            "flakes": 0,
            "swing": swing_angle(t),
        }
        img = self.backdrop(t, cold)
        img = self.far_shore(img, cold)
        img = self.lake(img, t, cold)
        img = self.meadow(img, t)
        img = self.tree(img, t)
        img = self.leafage(img, t)
        img = self.rays(img, t, cold)
        img = self.swing(img, t)
        img = self.fish(img, t)
        img = self.butterfly(img, t)
        img = self.falling(img, t)
        img = self.snowfall(img, t)
        return np.clip(img * self.texture, 0.0, 1.0)

    def tone(self, table: np.ndarray) -> np.ndarray:
        return (self.weights @ table).astype(F32)

    def caption(self) -> str:
        s = self.stats
        if not s:  # nothing drawn yet
            return super().caption()
        kind = "flakes" if s["season"] == "winter" else "leaves"
        count = s[kind]
        return (
            f"{s['season']:<10}sparkles {s['sparkles']:3d}    {kind} {count:2d}    "
            f"swing {s['swing']:+.1f}°"
        )

    def wind(self, t: float) -> float:
        return 0.7 * math.sin(turns(t, 9)) + 0.3 * math.sin(turns(t, 23) + 1.3)

    def backdrop(self, t: float, cold: float) -> np.ndarray:
        x, y = self.XX, self.YY
        ridge = 37.0 + 3.0 * (value2(x[0] * 0.05, x[0] * 0, self.seed + 17) - 0.5) * 2
        depth = np.clip((y - ridge[None, :]) / (TREETOPS - ridge[None, :]), 0.0, 1.0)[..., None]
        hill = self.tone(HILL) + (self.tone(HILL_FOOT) - self.tone(HILL)) * depth
        high = np.clip(1.0 - y / 20.0, 0.0, 1.0)[..., None]  # the sky deepens towards the top
        sky = self.tone(SKY) + (self.tone(SKY_HIGH) - self.tone(SKY)) * high
        over = np.clip(ridge[None, :] - y + 0.5, 0.0, 1.0)[..., None]
        img = (hill * (1 - over) + sky * over).astype(F32)
        # a warm glow under the leaves where the sun gets through
        glow = np.exp(-(((x - SUN[0]) / 9) ** 2) - ((y - SUN[1] - 4) / 5) ** 2) * (1 - cold)
        return img + glow[..., None] * (RAY - img) * 0.8

    def far_shore(self, img: np.ndarray, cold: float) -> np.ndarray:
        x, y = self.XX, self.YY
        pines = (y >= self.tops[None, :]) & (y < 79)
        speck = fbm(x * 0.7, y * 0.9, self.seed + 18)
        lit = np.clip((speck - 0.55) * 3.0, 0.0, 1.0)[..., None]
        if cold > 0:  # snow caught in the far trees
            lit = lit + cold * (self.r1 > 0.86)[..., None] * 0.8
        trees = self.tone(PINES) + (self.tone(PINES_LIT) - self.tone(PINES)) * lit
        img = np.where(pines[..., None], trees, img)
        haze = (y >= 79) & (y < WATER)
        k = np.clip((y - 78) / 7.0, 0.0, 1.0)[..., None] ** 1.5
        mist = self.tone(PINES) + (self.tone(MIST) - self.tone(PINES)) * k
        return np.where(haze[..., None], mist, img).astype(F32)

    def lake(self, img: np.ndarray, t: float, cold: float) -> np.ndarray:
        x, y = self.XX, self.YY
        far, mid, near = self.tone(DEEP), self.tone(OPEN), self.tone(NEAR)
        u = ((y - WATER) / (self.shore[None, :] - WATER))[..., None]
        water = np.where(
            u < 0.45,
            far + (mid - far) * np.clip(u / 0.45, 0, 1),
            mid + (near - mid) * np.clip((u - 0.45) / 0.55, 0, 1) ** 1.3,
        )
        a = turns(t, 1)
        ripple = value2(x * 0.1 + 6 * math.cos(a), y * 0.8 + 6 * math.sin(a), self.seed + 19)
        water = water * (0.9 + 0.2 * ripple[..., None])
        # the sun's reflection: bright in summer, softer in autumn, gone under winter cloud
        sun = (1.0 - cold) * (1.0 - 0.25 * self.weights[1])
        k = np.clip(self.shine * sun * (0.85 + 0.3 * ripple), 0.0, 1.0)[..., None]
        water = water + (self.tone(SHINE) - water) * k
        img = np.where(self.water[..., None], water, img).astype(F32)
        return self.sparkle(img, t)

    def sparkle(self, img: np.ndarray, t: float) -> np.ndarray:
        # the brightest-twinkling dots of water light up, as many as the year calls for
        g = self.glints
        wobble = 1.0 + 0.1 * math.sin(turns(t, 53)) + 0.06 * math.sin(turns(t, 97) + 2.0)
        n = min(int(round(float(curve(t, GLINTS)) * wobble)), len(g["x"]) - 1)
        self.stats["sparkles"] = n
        if n <= 0:
            return img
        twinkle = 0.5 + 0.5 * np.sin(g["rate"] * (t % LOOP) + g["phase"])
        best = np.argpartition(-(twinkle**6) * g["weight"], n)[:n]
        splat(img, g["x"][best], g["y"][best], GLINT, 0.55 + 0.4 * twinkle[best])
        return img

    def meadow(self, img: np.ndarray, t: float) -> np.ndarray:
        x, y = self.XX, self.YY
        autumn = keyed(t, TURN)  # the grass stays gold under the first snow
        fallen = keyed(t, FALLEN)
        # the shade shrinks to its middle as the leaves fall, and grows back in spring
        reach = float(curve(t, SHADE))
        keep = np.clip((reach - self.core) / 0.04 + 0.5, 0.0, 1.0) * (0.55 + 0.45 * min(reach, 1.0))
        sunlit = 1.0 - (1.0 - self.sunlit) * keep
        light = sunlit * 0.8 + 0.35 * (self.grain - 0.5) + 0.12 + self.blades
        light = np.clip(light, 0.0, 1.0)
        green = ramp(MEADOW["summer"], light)
        gold = ramp(MEADOW["autumn"], light)
        grass = green + (gold - green) * autumn
        if fallen > 0:
            leafy = ramp(MEADOW["fallen"], light)
            grass = grass + (leafy - grass) * (fallen * (self.r2 < 0.18 * fallen))[..., None]
        # tufts of grass stand up from the near bank, brighter in the sun
        blade = 1.0 + 3.0 * hash2(x[0], x[0] * 0 + 4, self.seed + 20) ** 2
        tufts = (y >= self.shore[None, :] - blade[None, :]) & (y < self.shore[None, :] + 5)
        bank = self.tone(BANK) * (0.82 + 0.3 * self.grain[..., None])
        bank = bank * (0.4 + 0.6 * sunlit[..., None])  # the bank lies in the shade too
        ground = np.where(tufts[..., None], bank, grass)
        land = self.land | (tufts & ~self.trunk & (y >= WATER))
        img = np.where(land[..., None], ground, img).astype(F32)
        cover = self.snow_cover(t)
        if cover is not None:
            img = np.where((self.land & cover)[..., None], self.snowfield, img)
            img = np.where((land & ~self.land & cover)[..., None], SNOW_BANK, img)
        return img

    def tree(self, img: np.ndarray, t: float) -> np.ndarray:
        x, y = self.XX, self.YY
        streaks = value2(x * 0.7, y * 0.06, self.seed + 21)
        bark = ramp(BARK, np.clip(streaks * 0.9 + 0.15 * (self.grain - 0.5), 0, 1))
        rim = np.clip(1.6 - (x - self.trunk_x[:, None]), 0.0, 1.0)[..., None] * 0.55
        bark = bark + (rgb(120, 92, 62) - bark) * rim
        img = np.where(self.trunk[..., None], bark, img)
        img = self.fronds(img, t)
        wood = np.maximum(self.limbs, self.twigs)[..., None]
        img = img + (WOOD - img) * wood
        snowy = keyed(t, SNOW) * 0.9
        if snowy > 0:  # a line of snow along the top of each limb
            cap = np.clip(np.roll(self.limbs, -1, axis=0) - self.limbs, 0.0, 1.0)[..., None]
            img = img + (SNOWY - img) * cap * snowy
        return img

    def fronds(self, img: np.ndarray, t: float) -> np.ndarray:
        # bare strands sway with the wind, the lower ends furthest; each point is shared
        # between the two columns it falls between
        f = self.frond
        xs = f["x"] + 1.2 * self.wind(t) * f["depth"]
        left = np.floor(xs)
        share = (xs - left).astype(F32)
        colour = FROND * f["tone"][:, None]
        splat(img, left, f["y"], colour, 0.9 * (1.0 - share))
        splat(img, left + 1, f["y"], colour, 0.9 * share)
        return img

    def leafage(self, img: np.ndarray, t: float) -> np.ndarray:
        foliage = float(curve(t, FOLIAGE))
        if foliage <= 0:
            return img
        turn = keyed(t, TURN)
        img, crown = self.crown_leaves(img, foliage, turn)
        img, on = self.strand_leaves(img, t, foliage, turn)
        img = self.limbs_through_leaves(img, foliage, crown | on)
        return img.astype(F32)

    def crown_leaves(self, img: np.ndarray, foliage: float, turn: float):
        # each dot has its moment to fall, clump by clump; leaves in front of the trunk go
        # first, so it shows early
        on = self.crown & (self.fall < np.where(self.trunk, foliage**2, foliage))
        shade = self.crown_shade[on]
        autumn = ramp(leaves.withered(LEAVES["autumn"], foliage), shade)
        turn = 1.0 if 0.0 < turn and foliage < 1.0 else turn  # the last leaves die brown
        out = img.copy()
        out[on] = ramp(LEAVES["summer"], shade) * (1.0 - turn) + autumn * turn
        return out, on

    def strand_leaves(self, img: np.ndarray, t: float, foliage: float, turn: float):
        sway = self.wind(t) * 0.9
        strands, shade = self.shifted(self.strands, sway), self.shifted(self.strand_shade, sway)
        on = (strands > 0.5) & (self.r2 >= 1.0 - foliage**2)  # the strands empty sooner
        summer = ramp(STRANDS["summer"], shade)
        autumn = ramp(STRANDS["autumn"], shade)
        return np.where(on[..., None], summer + (autumn - summer) * turn, img), on

    def limbs_through_leaves(self, img: np.ndarray, foliage: float, leafy: np.ndarray):
        # as the leaves thin, limbs and twigs show through wherever no clump hangs in front
        bare = np.clip((0.97 - foliage) / 0.45, 0.0, 1.0)
        if bare > 0:
            wood = np.maximum(self.limbs, self.twigs) * (leafy & (self.front < bare))
            img = img + (WOOD - img) * wood[..., None]
        return img

    def shifted(self, field: np.ndarray, sway: float) -> np.ndarray:
        # strands swing more the further they hang below their branch
        depth = np.clip((self.YY - self.strand_top[None, :]) / 40.0, 0.0, 1.0) ** 1.5
        src = np.clip(self.XX - sway * depth, 0, W - 1.001)
        i = src.astype(np.intp)
        f = (src - i).astype(F32)
        rows = np.arange(H)[:, None]
        a = field[rows, i].astype(F32)
        b = field[rows, np.minimum(i + 1, W - 1)].astype(F32)
        return a * (1 - f) + b * f

    def rays(self, img: np.ndarray, t: float, cold: float) -> np.ndarray:
        strength = (1.0 - cold) * (0.55 + 0.45 * float(curve(t, FOLIAGE)))
        if strength <= 0:
            return img
        x, y = self.XX, self.YY
        beams = np.zeros(x.shape, F32)
        for k, (x0, y0, slope, half, power) in enumerate(SHAFTS):
            across = np.abs(x - x0 - slope * (y - y0)) / math.hypot(1.0, slope)
            width = half * (0.6 + 0.8 * np.clip((y - y0) / 70.0, 0.0, 1.0))
            pulse = 0.8 + 0.2 * math.sin(turns(t, 3 + k) + k)
            beams += power * pulse * np.exp(-((across / width) ** 2))
        start = np.clip((y - 36.0) / 6.0, 0.0, 1.0)
        end = np.clip((122.0 - y) / 14.0, 0.0, 1.0)
        light = beams * start * end * strength * ~self.trunk
        return img + light[..., None] * RAY

    def swing(self, img: np.ndarray, t: float) -> np.ndarray:
        x, y = self.XX, self.YY
        sx, sy, half = SEAT
        angle = math.radians(swing_angle(t))
        reach = sy - (ROPES[0][1] + ROPES[1][1]) / 2
        cx = sx + reach * math.sin(angle)
        cy = round(sy - reach * (1 - math.cos(angle)))
        for (rx, ry), end in zip(ROPES, (cx - 11.0, cx + 12.0), strict=True):
            k = line(x, y, (rx, ry), (end, cy), 0.4)
            img = img + (ROPE - img) * k[..., None] * 0.9
        seat = (np.abs(x - cx) <= half + 0.01) & (y >= cy) & (y < cy + 3)
        face = np.select([y == cy, y == cy + 1], [0, 1], 2)
        colours = np.stack(PLANK)[face]
        img = np.where(seat[..., None], colours, img)
        # the seat's shadow on the grass, blue on snow
        snow = keyed(t, SNOW)
        shadow = np.exp(-(((x - cx - 5) / 9) ** 2) - ((y - 127.5) / 1.2) ** 2) * self.land
        shade = SHADOW + (rgb(178, 196, 232) - SHADOW) * snow
        img = img + (shade - img) * (shadow * (0.45 + 0.1 * snow))[..., None]
        if snow > 0:
            cap = ((np.abs(x - cx) <= half - 0.5) & (y == cy - 1)).astype(F32)
            img = img + (SNOWY - img) * (cap * snow)[..., None]
        return img

    def fish(self, img: np.ndarray, t: float) -> np.ndarray:
        x, y = self.XX, self.YY
        t %= LOOP
        for t0, x0, y0, x1, y1, height in LEAPS:
            age = t - t0
            if 0 <= age <= LEAP:
                u = age / LEAP
                fx = x0 + (x1 - x0) * u
                fy = y0 + (y1 - y0) * u - height * 4 * u * (1 - u)
                vy = (y1 - y0) - height * 4 * (1 - 2 * u)
                head = (fx + 1.3, fy + vy / max(abs(x1 - x0), 1) * 1.3)
                body = line(x, y, (fx - 1.3, fy - (head[1] - fy)), head, 0.75)
                img = img + (FISH - img) * body[..., None]
            for cx, cy, since in ((x0, y0, age), (x1, y1, age - LEAP)):
                self.ring(img, cx, cy, since, 7.0)
        return img

    def ring(self, img: np.ndarray, cx: float, cy: float, age: float, size: float) -> None:
        # an expanding ripple, three times wider than tall, fading as it grows
        span = 1.4
        if not 0.0 <= age <= span:
            return
        r = 1.0 + size * age / span
        x0, x1 = max(int(cx - 3 * r) - 3, 0), min(int(cx + 3 * r) + 4, W)
        y0, y1 = max(int(cy - r) - 3, 0), min(int(cy + r) + 4, H)
        if x0 >= x1 or y0 >= y1:
            return
        x, y = self.XX[y0:y1, x0:x1], self.YY[y0:y1, x0:x1]
        d = np.hypot((x - cx) / 3.0, y - cy)
        k = np.clip(1.0 - np.abs(d - r) * 3.0 / 1.6, 0.0, 1.0) * (1 - age / span)
        k *= self.water[y0:y1, x0:x1]
        patch = img[y0:y1, x0:x1]
        patch += (GLINT - patch) * (k * 0.55)[..., None]

    def butterfly(self, img: np.ndarray, t: float) -> np.ndarray:
        at = catmull(FLIGHT, t % LOOP)
        if at is None:
            return img
        bx, by = at
        open_wings = math.sin(TAU * 5.0 * t) > 0
        spots = ((-1, -1), (1, -1), (-1, 1), (1, 1)) if open_wings else ((-1, 0), (1, 0))
        for dx, dy in spots:
            px, py = int(round(bx + dx * 0.5)), int(round(by + dy * 0.5))
            if 0 <= px < W and 0 <= py < H:
                img[py, px] = WINGS
        return img

    def flight(self, k: np.ndarray, cycle: np.ndarray) -> dict[str, np.ndarray]:
        """Where leaf ``k`` starts and lands on its ``cycle``-th fall."""
        h = [hash2(k + 101 * j, cycle, self.seed + 30) for j in range(7)]
        from_curtain = h[0] < 0.72
        x0 = np.where(from_curtain, 2 + 54 * h[1], 86 + 26 * h[1])
        on_water = h[3] < 0.62
        y1 = np.where(on_water, 90 + 24 * h[2], 122 + 30 * h[2])
        return {
            "x0": x0,
            "y0": 30 + 30 * h[2] * h[4],
            "y1": y1,
            "drift": (h[4] - 0.35) * 12,
            "wobble": 0.5 + 0.5 * h[5],
            "phase": TAU * h[1],
            "water": on_water,
            "hue": h[6],
        }

    def falling(self, img: np.ndarray, t: float) -> np.ndarray:
        t %= LOOP
        n = int(math.floor(float(curve(t, ALOFT)) + 0.5))
        self.stats["leaves"] = n
        if n <= 0:
            return img
        k = np.arange(n)
        life = 4.0 + 2.0 * self.rand[0, k]
        age = np.maximum(t - self.leaf_on[k], 0.0)
        cycle = np.floor(age / life)
        u = age / life - cycle
        f = self.flight(k, cycle)
        lx = f["x0"] + f["drift"] * u + 1.8 * np.sin(TAU * f["wobble"] * age + f["phase"])
        ly = f["y0"] + (f["y1"] - f["y0"]) * u**1.1
        w = self.weights
        pick = (f["hue"] * 3).astype(int) % 3
        colour = GREEN_LEAF[pick] * w[0] + GOLD_LEAF[pick] * (w[1] + w[2])
        px, py = np.round(lx), np.round(ly)
        splat(img, px, py, colour, 1.0)
        flat = np.sin(TAU * 1.7 * age + f["phase"]) > -0.3  # a tumbling leaf shows its face
        splat(img, px[flat] + 1, py[flat], colour[flat], 0.85)
        # the last leaf to land on the water from each branch leaves a ring behind
        landed = cycle >= 1
        if landed.any():
            last = self.flight(k[landed], cycle[landed] - 1)
            since = age[landed] - cycle[landed] * life[landed]
            for i in np.nonzero(last["water"] & (since < 1.4))[0]:
                lx0 = last["x0"][i] + last["drift"][i]
                self.ring(img, lx0, last["y1"][i], since[i], 2.5)
        return img

    def snowfall(self, img: np.ndarray, t: float) -> np.ndarray:
        start, end = FLURRY
        t %= LOOP
        if not start <= t <= end:
            return img
        fade = min(1.0, (t - start) / 0.3, (end - t) / 0.3)
        r = self.rand[:, 128 : 128 + FLAKES]
        speed = 9 + 8 * r[0]
        span_y, span_x = H + 6, W + 6
        fy = (r[1] * span_y + speed * (t - start)) % span_y - 3
        drift = 2.5 * np.sin(TAU * 0.3 * t + TAU * r[3]) + 3 * (t - start)
        fx = (r[2] * span_x + drift) % span_x - 3
        seen = (fy >= 0) & (fy < H) & (fx >= 0) & (fx < W)
        self.stats["flakes"] = int(seen.sum())
        px, py = fx[seen].astype(np.intp), fy[seen].astype(np.intp)
        splat(img, px, py, SNOWY, fade)
        big = r[4, seen] > 0.8  # the nearest flakes are bigger
        splat(img, px[big], py[big] + 1, SNOWY, fade * 0.7)
        return img
