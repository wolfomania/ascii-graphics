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

from ..cells import along, blobs, catmull, line, lookup, polygon, rank, splat
from ..draw import box_blur
from ..noise import fbm, hash2, value2
from . import lakeside_leaves as leaves
from . import lakeside_light as sunlight
from .base import Look, Scene
from .lakeside_maps import DRIFT_LEVELS, SHADE_ORDER, SNOW_ARRIVES, SNOW_MELTS, SUN_MAP, digits
from .lakeside_sky import FarSide, season_mix
from .lakeside_strands import (
    SPRING_FROM,
    SWAY_BARE,
    SWAY_LAG,
    SWAY_LEAVES,
    bare_shown,
    bare_strands,
    grow_strands,
    leaves_kept,
    opacity,
    sway,
    tint_scale,
)
from .lakeside_wood import LIMBS, TWIGS, bark_light, fine_twigs, paint, wood_alpha, wood_light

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
TURN = ((5.4, 0), (6.8, 1), (15.1, 1), (15.3, 0))  # green to orange; green again under the snow
COLD = ((12.6, 0), (13.6, 1), (19.3, 1), (20.4, 0))  # winter light and grey water
SNOW = ((13.2, 0), (15.0, 1), (19.4, 1), (20.6, 0))  # snow lying on the ground
GOLDEN = ((9.0, 0), (12.4, 1), (15.1, 1), (15.3, 0))  # the grass turns deeper gold as leaves fall
FALLEN = ((9.0, 0), (12.6, 1), (13.0, 1), (14.0, 0.45), (14.6, 0.3), (15.2, 0))  # leaves in grass
LEAF_LITTER = 0.1  # share of the meadow they cover once all are down
# before they fall, the crown's leaves take the colours of a tree with only RIPEN's share
# of its leaves left, and their shades drift apart dot by dot, by up to SPECKLE
RIPEN = ((8.3, 1.0), (10.5, 0.85), (15.3, 0.85), (15.4, 1.0))
SPECKLE = ((8.3, 0.0), (10.5, 0.35), (12.5, 0.2), (15.3, 0.2), (15.4, 0.0))
# in spring the crown leafs out at random dots, and its young leaves let some of the light
# through at first: the share of its leaves out, and how much of the light they stop. The first
# leaves are a cold dark grey, and green over CHILL
LEAF_OUT = ((17.0, 0.0), (19.05, 0.0), (19.2, 0.04), (19.4, 0.15), (19.6, 0.28), (19.8, 0.49),
            (20.0, 0.73), (20.2, 0.87), (20.4, 0.96), (20.6, 0.99), (20.9, 1.0))
YOUNG = ((17.0, 0.55), (19.6, 0.6), (20.0, 0.7), (20.2, 0.78), (20.4, 0.86), (20.6, 0.93),
         (20.9, 1.0), (21.0, 1.0))
BUD, CHILL = rgb(48, 60, 64), ((17.0, 1.0), (19.4, 1.0), (20.1, 0.0), (21.0, 0.0))
FLURRY = (12.9, 19.9)  # snow falls between these seconds
# the rest are joined by straight lines, not eased
# share of the leaves still on the willow, as measured in the original
FOLIAGE = ((9.6, 1.0), (10.1, 0.89), (11.0, 0.72), (12.0, 0.5), (12.8, 0.33), (13.7, 0.21),
           (14.3, 0.1), (15.3, 0.0), (19.0, 0.0), (19.4, 0.13), (19.8, 0.46), (20.2, 0.78),
           (20.6, 0.96), (20.9, 1.0))
# how far the shade under the tree reaches from its middle (1 = summer's outline)
SHADE = ((8.0, 1.2), (8.3, 0.84), (8.6, 0.63), (9.0, 0.56), (9.5, 0.5), (10.0, 0.42),
         (10.5, 0.34), (11.0, 0.27), (11.5, 0.2), (12.0, 0.12), (12.5, 0.03), (12.9, 0.02),
         (13.1, 0.0), (19.7, 0.0), (19.8, 0.25), (20.0, 0.33), (20.2, 0.42), (20.4, 0.52),
         (20.6, 0.6), (20.8, 0.85), (20.95, 1.2))  # how much of the meadow's shade is left
SETTLE = (13.6, 15.05)  # each dot of the meadow is half white between these seconds...
THAW = (19.5, 20.65)  # ...and half melted between these, patch by patch as the maps say
SNOW_EDGE = (0.45, 0.4)  # seconds by which a dot's snow comes, and goes, early or late at most
VEIL = 0.42  # fresh snow whitens a dot over this many seconds...
THIN = 0.59  # ...and melting snow thins away over this many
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
WATER = 86  # first row of open water
# the near shore, (column, row), measured where grass and water meet
SHORE = ((0, 121.4), (35, 121.4), (37, 120.3), (55, 120.3), (58, 119.4), (61, 118.2), (71, 118.2),
         (73, 118.9), (83, 118.9), (85, 117.8), (99, 117.8), (101, 116.6), (135, 116.6))
TRUNK = ((0, 119), (22, 119), (23, 118), (42, 118), (43, 117), (52, 117), (53, 116), (65, 116),
         (66, 115), (92, 115), (93, 116), (110, 116), (111, 115), (112, 115), (113, 114),
         (114, 114), (115, 113), (116, 113), (117, 112), (118, 112), (119, 111), (121, 111),
         (122, 110), (124, 110), (125, 109), (126, 109), (127, 110))  # (row, first column)
ROOTS = 128  # first row below the trunk
CROWN = ((0, 44), (12, 40), (26, 37), (40, 40), (47, 45), (56, 45), (60, 37), (66, 34),
         (76, 34), (82, 37), (92, 40), (100, 44), (106, 42), (114, 38), (122, 37),
         (135, 37))  # lower edge of the crown of leaves: (x, row)
# sky holes, as (x, row, half width, half height, share of dots open)
GAPS = ((-0.8, 26.7, 13, 6.2, 1), (25.2, 17.7, 3, 3.1, 0.9), (28.8, 24.5, 4.2, 4, 1),
        (103.1, -0.4, 6.3, 3, 1), (93.4, 26, 2.8, 1.5, 0.7), (12.4, 28.4, 1.9, 2.7, 1))
HOLE_GLOW = (0.8, 3)  # leaves round a sky hole catch its light: how much, and how many dots out
FLUTTER = (0.45, 0.85)  # leaves turning in the wind: how far along the shades at most, how rarely
LIGHT = ((20, 15, 9, 9, 1.48), (74, 28, 16, 17, 0.46), (43, 14, 12, 18, 1.14),
         (22, 29, 21, 7, 1.19), (118, 0, 20, 3, 0.36), (70, 18, 18, 5, 0.39), (96, 4, 11, 8, 0.81),
         (61, 35, 7, 8, 0.67), (6, 20, 9, 5, 0.66), (29, 19, 9, 10, 1.47))  # sunlit leaves
DARK = ((113, 12, 19, 10, 0.41), (27, 19, 19, 18, 2.01), (112, 27, 9, 9, 0.6),
        (60, 22, 16, 18, 0.85), (94, 8, 14, 9, 0.83), (39, 32, 11, 4, 0.41))  # deep shade
# the two limbs that arch left from the trunk: (x, y, half thickness); they are drawn from
# the Bézier curves in lakeside_wood, and these centre lines are where the strands hang from
UPPER = ((122, 23.1, 4.4), (117, 23.1, 4.1), (114, 20.9, 4.2), (108, 15.2, 3.4), (102, 14.0, 3.6),
         (96, 11.4, 2.9), (90, 9.2, 3.0), (84, 6.5, 3.8), (78, 5.1, 3.8), (72, 4.7, 3.1),
         (66, 4.1, 2.7), (60, 3.9, 2.6), (54, 3.0, 1.7), (48, 2.5, 2.0), (42, 3.0, 1.7),
         (36, 3.0, 1.7), (30, 3.1, 1.6), (24, 3.2, 1.6), (18, 4.1, 1.6), (12, 4.7, 1.3),
         (6, 5.0, 1.5), (0, 5.5, 1.1))
LOWER = ((122, 56.0, 3.0), (117, 54.0, 2.8), (114, 52.5, 3.0), (111, 49.7, 3.0), (108, 47.1, 2.9),
         (105, 45.0, 3.3), (102, 43.1, 3.3), (99, 41.5, 2.4), (96, 38.9, 2.2), (93, 37.6, 2.3),
         (90, 35.6, 2.3), (86, 34.4, 2.5), (81, 33.5, 2.0), (75, 32.5, 1.7), (69, 32.0, 1.5),
         (63, 31.9, 1.5), (57, 31.6, 1.1), (51, 32.5, 1.4), (45, 32.5, 1.1), (39, 34.0, 1.2),
         (33, 34.6, 1.1), (27, 36.5, 1.0), (21, 38.6, 1.2), (15, 40.6, 1.1), (9, 42.9, 0.6),
         (4, 45.4, 0.7), (0, 49.8, 1.0))
# the strip of bank by the water beyond the tree's shadow, sharp edged: how much sun each
# part of it gets, and its outline
BANK_SUN = (
    (1.0, ((56, 100), (77, 100), (77, 121), (72, 121), (70, 123), (56, 124.5))),
    (0.5, ((77, 100), (93, 100), (93, 120), (86, 120), (86, 121), (77, 121))),
    (0.65, ((93, 100), (101, 100), (101, 120), (93, 120))),
    (0.6, ((101, 100), (112, 100), (112, 120), (101, 120))),
    (1.0, ((101, 100), (112, 100), (112, 119), (101, 119))),
)
LAKE_END = 120  # first row below the water, which ends at the shore
BEAMS_FROM = 36  # first row that a shaft of sunlight reaches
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
GLINT = rgb(235, 252, 240)  # a sparkle on the water (the water's own colours: lakeside_light)
BANK = seasons((182, 216, 88), (226, 205, 88), (135, 114, 69))
LEAVES = {"summer": ((10, 26, 10), (26, 48, 20), (48, 75, 29), (74, 105, 36), (114, 145, 50),
                     (188, 222, 106)),
          "autumn": ((39, 19, 9), (76, 29, 13), (121, 47, 20), (174, 70, 25), (229, 114, 47),
                     (255, 198, 106))}
STRANDS = {"summer": ((49, 78, 47), (107, 138, 67), (138, 167, 74), (171, 197, 90),
                      (234, 249, 118)),
           "autumn": ((140, 72, 28), (187, 115, 47), (232, 133, 47), (246, 161, 62),
                      (255, 215, 101))}
MEADOW = {"summer": ((13, 30, 13), (32, 59, 25), (45, 73, 29), (129, 159, 47), (211, 241, 94)),
          "autumn": ((28, 29, 14), (43, 50, 20), (71, 71, 34), (172, 158, 53), (255, 235, 97)),
          "late": ((38, 36, 15), (60, 57, 27), (94, 84, 47), (164, 140, 47), (255, 227, 92)),
          "fallen": ((80, 52, 18), (130, 84, 26), (190, 128, 42), (235, 178, 62),
                     (252, 206, 82))}
SNOWFIELD = ((175, 189, 221), (204, 218, 241), (224, 239, 252), (244, 250, 253), (249, 253, 254))
BARK = ((0, 0, 0), (37, 27, 20), (66, 54, 43), (95, 83, 69), (125, 113, 96))  # black to lit rim
WOOD = seasons((34, 31, 21), (50, 37, 22), (42, 39, 35))  # limbs and twigs, in each season's light
# how much of the sky the fine twigs hide: under the snow they all but vanish until the
# spring leaves hide them anyway
FINE = ((14.1, 0.75), (14.3, 0.45), (14.6, 0.23), (14.9, 0.16), (20.4, 0.16), (20.9, 0.75))
FROND = ((54, 59, 64), (90, 90, 83), (134, 122, 96))  # bare strands: shaded, plain, lit
ROPE = rgb(206, 192, 150)
PLANK = (rgb(186, 178, 138), rgb(122, 117, 99), rgb(72, 78, 64))  # top, face, underside
SNOWY = rgb(236, 243, 250)
SNOW_BANK = rgb(150, 165, 182)  # snow on the grass along the shore, in the water's shadow
SNOW_SHADE = rgb(160, 174, 202)  # snow where the tree's shade comes back to it in spring
GRASS_COLD = np.array((0.75, 0.71, 0.92), np.float32)  # grass in winter's grey light, per channel
FISH = rgb(26, 44, 48)
SEAT_SHADOW = (126, 128, -10.5, 7.0, 11.0)  # rows it covers; where it starts, fades, ends
SEAT_DIM = np.array(((0.56, 0.56, 0.62), (0.86, 0.91, 0.95)), np.float32)  # on grass, on snow
GREEN_LEAF = np.stack([rgb(150, 186, 70), rgb(196, 222, 98), rgb(122, 160, 58)])
GOLD_LEAF = np.stack([rgb(232, 112, 36), rgb(250, 170, 60), rgb(206, 170, 110)])
WINGS = rgb(246, 242, 224)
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


def leaf_turn(t: float, foliage: float) -> float:
    """How far the crown's leaves have turned: once they start to fall, the last die brown."""
    if 0.0 < foliage < 1.0 and t % LOOP < SPRING_FROM:
        return 1.0
    return keyed(t, TURN)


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
        self.far = FarSide(WATER, W)  # sky, hills and the far shore, in each season
        self.tops = self.far.tops
        self.water = (y >= WATER) & (y < self.shore[None, :]) & ~self.trunk
        self.land = (y >= self.shore[None, :]) & ~self.trunk
        # a few tables of fixed random numbers, one value per dot or per particle
        self.r1 = hash2(x, y, seed + 3)
        self.r2 = hash2(x, y, seed + 4)
        self.drift = hash2(x, y, seed + 9)  # which way each leaf's shade drifts as it ages
        self.rand = hash2(np.arange(256)[None, :], np.arange(16)[:, None], seed + 5)
        self.grain = fbm(x * 0.3, y * 0.6, seed + 6)
        self.crown, self.crown_shade, self.opening = self.grow_crown()
        self.strands, self.strand_shade, self.strand_top = self.hang_strands()
        self.limbs, self.twigs = self.grow_wood()
        self.frond = self.bare_fronds()
        self.sunlit = self.dapple()
        self.ground_fields()
        # the light on the lake: the sun's glare in each season, the shafts, the water's colours
        box = sunlight.GLARE_BOX
        self.shine = (
            np.stack(
                [
                    scale * sunlight.glare_field(x[box], y[box], core, halo, column)
                    for core, halo, column, scale in sunlight.GLARES
                ]
            )
            * self.water[box]
        ).astype(F32)
        self.flickers: dict = {}  # patterns of the glare's flicker, made once when first needed
        self.beams = sunlight.shaft_cover(x, y)
        rows = np.arange(BEAMS_FROM, LAKE_END)
        self.beam_light = sunlight.by_row(sunlight.LIGHT_ROWS, sunlight.LIGHT, rows)
        self.water_tones = sunlight.by_row(sunlight.WATER_ROWS, sunlight.WATER, rows[rows >= WATER])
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
        opening = leaves.sky_holes(x, y, GAPS, s + 110)  # the sky shows through soft holes
        crown = leaves.crown_mask(x, y, along(CROWN, x[0])[None, :], opening, s + 120)
        # broad light and dark zones, bent so that no spot shows as a disc, under leaf clumps
        bend = 4.0 * (value2(x * 0.08, y * 0.1, s + 130) - 0.5)
        zones = blobs(x + bend, y + 0.6 * bend, LIGHT) - blobs(x + bend, y + 0.6 * bend, DARK)
        lit, reach = HOLE_GLOW
        glow = lit * box_blur(opening, reach)  # the light round the holes
        shade = zones + 0.16 * leaves.leaf_texture(x, y, crown, s + 140) + glow
        shade = leaves.shade_of(rank(shade, crown))
        # the order in which dots lose their leaf: one by one all over the crown, the shaded
        # ones a little sooner; ``front`` says which clumps hide the wood behind them
        self.fall = leaves.fall_order(x, y, crown, s + 150, clumpy=0.2, shade=shade, lead=0.45)
        self.sprout = hash2(x, y, s + 170)  # in spring they come back at random dots
        self.rhythm = leaves.flutter_rhythm(x, y, s + 180)  # how each leaf turns in the wind
        self.front = leaves.fall_order(x, y, np.ones(x.shape, bool), s + 160)
        return crown, shade, opening

    def grow_wood(self) -> tuple[np.ndarray, np.ndarray]:
        x, y = self.XX, self.YY
        bare = ~self.trunk  # the trunk's rim hides where the limbs join it
        width = np.zeros(x.shape, F32)  # each branch's half thickness, where it lies
        limbs, twigs = paint(x, y, LIMBS, width) * bare, paint(x, y, TWIGS, width) * bare
        # the light on the wood and the bark never changes, so it is worked out only once
        wood = np.maximum(limbs, twigs)
        self.wood_mix = wood_alpha(wood, width)
        self.fine = (fine_twigs(H, W) & bare).astype(F32)
        self.wood_tone = wood_light(wood, self.grain)
        self.snow_cap = np.clip(np.roll(limbs, -1, axis=0) - limbs, 0.0, 1.0)
        self.bark = ramp(BARK, bark_light(x, y, self.trunk_x, self.seed + 21))
        # tufts of the meadow creep over the foot of the trunk, more of them the lower down
        chance = np.interp(y, (ROOTS - 4, ROOTS - 3, ROOTS - 2, ROOTS - 1), (0.0, 0.1, 0.3, 0.65))
        self.foot = self.trunk & (value2(x * 0.4, y * 0.6, self.seed + 23) > 1 - chance)
        return limbs, twigs

    def hang_strands(self):
        # every leaf dot of every strand, how it is lit, and where its strand starts
        col = np.arange(W, dtype=F32)
        return grow_strands(self.seed, along(CROWN, col), along([p[:2] for p in LOWER], col))

    def bare_fronds(self) -> dict[str, np.ndarray]:
        # every dot of the strands that stay bare, with where each strand starts
        col = np.arange(W, dtype=F32)
        return bare_strands(self.seed, along(CROWN, col), along([p[:2] for p in LOWER], col))

    def dapple(self) -> np.ndarray:
        x, y = self.XX, self.YY
        # the sun and the shade on the meadow, two dots to a digit, as measured
        meadow = lookup(digits(SUN_MAP) / 9, (x - 0.5) / 2, (y - 122.5) / 2)
        bank = np.zeros(x.shape, F32)
        for share, pts in BANK_SUN:
            bank = np.maximum(bank, share * polygon(x, y, pts).astype(F32))
        # its light changes over a few columns, not from one to the next
        wide = np.pad(bank, ((0, 0), (3, 3)), mode="edge")
        bank = sum(wide[:, i : i + W] for i in range(7)) / 7.0
        return np.clip(np.maximum(meadow, bank), 0.0, 1.0)

    def glint_cells(self) -> dict[str, np.ndarray]:
        # the dots of water a sparkle can light up, and for each season the odds of each dot
        ys, xs = np.nonzero(self.water)
        odds = sunlight.sparkle_odds(xs.astype(F32), ys.astype(F32))
        return {"x": xs, "y": ys, "odds": odds}

    def ground_fields(self) -> None:
        """Fixed fields that order how shade, snow and thaw spread over the meadow."""
        x, y, s = self.XX, self.YY, self.seed
        # the order in which the shade leaves the grass, with ragged edges: 0 is the last
        # dot to lose its shade in autumn, and the first to get it back in spring
        order = lookup(digits(SHADE_ORDER), (x - 1.5) / 4, (y - 122.5) / 4)
        order += 2.0 * (fbm(x * 0.6, y * 0.9, s + 47) - 0.5) + 0.3 * (self.r1 - 0.5)
        self.core = 1.0 - rank(order, self.land)
        # when each dot is half white with snow, and half melted again: the measured time of
        # its patch, give or take a little, so that the snow comes and goes with ragged edges
        early, late = SNOW_EDGE
        self.settles = self.patch_time(SNOW_ARRIVES, SETTLE) + early * (hash2(x, y, s + 48) - 0.5)
        self.melts = self.patch_time(SNOW_MELTS, THAW) + late * (hash2(x, y, s + 49) - 0.5)
        offset = 3.0 * hash2(x[0], x[0] * 0 + 5, s + 43)[None, :]
        stroke = hash2(x, np.floor(y / 3.0 + offset), s + 44)
        tip = 0.5 - (y / 3.0 + offset) % 1.0  # each blade is lighter towards its tip
        self.blades = 0.3 * (stroke - 0.5) + 0.14 * tip  # short upright blades of grass
        # snow lies white on the open meadow and blue in the hollows, as measured
        level = lookup(digits(DRIFT_LEVELS) / 9, (x - 2) / 5, (y - 118) / 5)
        level = level + 0.2 * (self.grain - 0.5)
        self.snowfield = ramp(SNOWFIELD, np.clip(level, 0.0, 1.0))

    def patch_time(self, rows: tuple[str, ...], span: tuple[float, float]) -> np.ndarray:
        """A measured map of times, one digit per 2x2 patch of meadow, read at every dot."""
        start, end = span
        level = lookup(digits(rows) / 9, (self.XX - 0.5) / 2, (self.YY - 116.5) / 2)
        return (start + (end - start) * level).astype(F32)

    def snow_cover(self, t: float) -> np.ndarray | None:
        """How thick the snow lies at ``t``, 0 to 1 at each dot; None when the ground is bare.

        Fresh snow comes as a veil that thickens over a few tenths of a second, and melting
        snow thins away the same way; either way a dot is half white at its own time.
        """
        t %= LOOP
        half = 0.5**0.5  # the cover is squared
        if SETTLE[0] - SNOW_EDGE[0] - VEIL <= t < 17.0:
            return np.clip(half + (t - self.settles) / VEIL, 0.0, 1.0) ** 2
        if 17.0 <= t < LOOP:
            gone = np.minimum(self.melts + half * THIN, LOOP - 0.05)  # all gone as the year turns
            return np.clip((gone - t) / THIN, 0.0, 1.0) ** 2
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
        img = self.backdrop(t)
        img = self.far_shore(img)
        img = self.lake(img, t)
        img = self.meadow(img, t)
        img = self.tree(img, t)
        img = self.leafage(img, t)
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

    def backdrop(self, t: float) -> np.ndarray:
        self.mix = season_mix(t)  # the far shore is drawn next, in the same mix
        img = np.empty((H, W, 3), F32)
        img[:WATER] = self.far.sky_and_hills(self.mix)
        img[WATER:] = img[WATER - 1]  # the water and the land are drawn over these rows
        return img

    def far_shore(self, img: np.ndarray) -> np.ndarray:
        return self.far.paint_shore(img, self.mix)

    def lake(self, img: np.ndarray, t: float) -> np.ndarray:
        # the water, by row, in the colours of the season; then the shafts and glare that light
        # it. All of it lies under the leaves, which are drawn later, so the shafts show only
        # where no leaf hides them
        mix = sunlight.season_mix(t, sunlight.WATER_TURN, sunlight.WATER_COLD)
        rows = slice(WATER, LAKE_END)
        water = np.tensordot(mix, self.water_tones, axes=1)
        img[rows] = np.where(self.water[rows, :, None], water[:, None, :], img[rows])
        img = self.shafts(img, t)
        img = self.glare(img, t, mix)
        return self.sparkle(img, t, mix)

    def shafts(self, img: np.ndarray, t: float) -> np.ndarray:
        # bands of sunlight that fan out from the gap above the swing, over sky, pines and water
        rows = slice(BEAMS_FROM, LAKE_END)
        mix = sunlight.season_mix(t, sunlight.SHAFT_TURN, sunlight.SHAFT_COLD)
        add = np.tensordot(mix, self.beam_light, axes=1)
        img[rows] += self.beams[rows, :, None] * add[:, None, :]
        return img

    def glare(self, img: np.ndarray, t: float, mix: np.ndarray) -> np.ndarray:
        # the sun's reflection swells and shrinks through the year and flickers; where it lifts
        # the water past the sun's colour the dots burn out to white
        box = sunlight.GLARE_BOX
        strength = sunlight.track(t, sunlight.GLARE_LEVEL)
        noise = sunlight.flicker(self.XX[box], self.YY[box], t, self.seed + 24, self.flickers)
        field = np.tensordot(mix, self.shine, axes=1) * (1.0 + sunlight.GLARE_FLICKER * noise)
        k = np.clip(strength * field, 0.0, sunlight.GLARE_MAX)
        sun = (mix @ (np.array(sunlight.SHINES, F32) / 255)).astype(F32)
        img[box] += (sun - img[box]) * k[..., None]
        return img

    def sparkle(self, img: np.ndarray, t: float, mix: np.ndarray) -> np.ndarray:
        # as many sparkles as the year calls for, dealt anew every tenth of a second
        g = self.glints
        wobble = 1.0 + 0.1 * math.sin(turns(t, 53)) + 0.06 * math.sin(turns(t, 97) + 2.0)
        n = int(round(float(curve(t, GLINTS)) * wobble))
        self.stats["sparkles"] = n
        n = min(n, sunlight.SPARKLE_CAP)
        if n <= 0:
            return img
        pick, alpha = sunlight.sparkles(g["odds"], mix, t, n, self.seed + 25)
        splat(img, g["x"][pick], g["y"][pick], GLINT, alpha)
        return img

    def meadow(self, img: np.ndarray, t: float) -> np.ndarray:
        x, y = self.XX, self.YY
        autumn = keyed(t, TURN)  # the grass stays gold under the first snow
        fallen = keyed(t, FALLEN)
        # the shade shrinks to its middle as the leaves fall, and grows back in spring
        reach = float(curve(t, SHADE))
        keep = np.clip((reach - self.core) / 0.04 + 0.5, 0.0, 1.0)
        sunlit = 1.0 - (1.0 - self.sunlit) * keep
        light = sunlit * 0.8 + 0.35 * (self.grain - 0.5) + 0.12 + self.blades
        light = np.clip(light, 0.0, 1.0)
        green = ramp(MEADOW["summer"], light)
        gold = ramp(MEADOW["autumn"], light)
        deep = keyed(t, GOLDEN)  # and turns a deeper gold as the leaves come down
        if deep > 0:
            gold = gold + (ramp(MEADOW["late"], light) - gold) * deep
        grass = green + (gold - green) * autumn
        grass = grass * (1.0 + (GRASS_COLD - 1.0) * self.weights[2])  # dimmed as winter comes
        if fallen > 0:  # the leaves on the ground dim only half as much in winter's light
            leafy = ramp(MEADOW["fallen"], light) * (1.0 + (GRASS_COLD - 1.0) * self.weights[2] / 2)
            grass = np.where((self.r2 < LEAF_LITTER * fallen)[..., None], leafy, grass)
        # tufts of grass stand up from the near bank, brighter in the sun
        blade = 1.0 + 3.0 * hash2(x[0], x[0] * 0 + 4, self.seed + 20) ** 2
        tufts = (y >= self.shore[None, :] - blade[None, :]) & (y < self.shore[None, :] + 5)
        bank = self.tone(BANK) * (0.82 + 0.3 * self.grain[..., None])
        bank = bank * (0.25 + 0.75 * sunlit[..., None])  # the bank lies in the shade too
        ground = np.where(tufts[..., None], bank, grass)
        land = self.land | (tufts & ~self.trunk & (y >= WATER))
        img = np.where(land[..., None], ground, img).astype(F32)
        cover = self.snow_cover(t)
        if cover is not None:
            snow = self.snowfield + (SNOW_SHADE - self.snowfield) * (1.0 - sunlit)[..., None]
            img = img + (snow - img) * (self.land * cover)[..., None]
            img = img + (SNOW_BANK - img) * ((land & ~self.land) * cover)[..., None]
        return img

    def tree(self, img: np.ndarray, t: float) -> np.ndarray:
        img = np.where(self.trunk[..., None], self.bark, img)
        img = np.where(self.foot[..., None], img[ROOTS], img)  # meadow over the trunk's foot
        img = self.fronds(img, t)
        tint = self.tone(WOOD)
        img = img + (tint * self.wood_tone[..., None] - img) * self.wood_seen(t)[..., None]
        snowy = keyed(t, SNOW) * 0.14
        if snowy > 0:  # a faint line of snow along the top of each limb
            img = img + (SNOWY - img) * self.snow_cap[..., None] * snowy
        return img

    def wood_seen(self, t: float) -> np.ndarray:
        """How much of the sky the limbs and twigs hide at ``t``."""
        return np.maximum(self.wood_mix, self.fine * float(curve(t, FINE)))

    def fronds(self, img: np.ndarray, t: float) -> np.ndarray:
        # bare strands sway with the wind, the lower ends furthest; they show as the leaves go
        f = self.frond
        shown = bare_shown(float(curve(t, FOLIAGE)), t % LOOP > SPRING_FROM)
        if shown > 0:
            col = sway(f, f["top"], self.wind(t - SWAY_LAG), SWAY_BARE)
            splat(img, col, f["y"], ramp(FROND, f["tone"]), 0.92 * shown)
        return img

    def leafage(self, img: np.ndarray, t: float) -> np.ndarray:
        foliage = float(curve(t, FOLIAGE))
        if foliage <= 0:
            return img
        turn = keyed(t, TURN)
        crowned = float(curve(t, LEAF_OUT)) if t % LOOP > SPRING_FROM else foliage
        img, crown = self.crown_leaves(img, t, crowned, leaf_turn(t, crowned))
        img, on = self.strand_leaves(img, t, foliage, turn)
        img = self.limbs_through_leaves(img, t, crowned, crown | on)
        return img.astype(F32)

    def crown_leaves(self, img: np.ndarray, t: float, foliage: float, turn: float):
        # each dot has its moment to fall; leaves in front of the trunk go first, so it shows
        # early
        spring = t % LOOP > SPRING_FROM
        order = self.sprout if spring else self.fall
        on = self.crown & (order < np.where(self.trunk, foliage**2, foliage))
        speckle = float(curve(t, SPECKLE))
        reach, rare = FLUTTER  # now and then a leaf turns, into the light or into shade
        turned = reach * leaves.flutter(self.rhythm[:, on], t % LOOP / LOOP, rare)
        shade = self.crown_shade[on] + speckle * (self.drift[on] - 0.5) + turned
        shade = np.clip(shade, 0.0, 1.0)
        aged = min(foliage, float(curve(t, RIPEN)))
        autumn = ramp(leaves.withered(LEAVES["autumn"], aged), shade)
        colour = ramp(LEAVES["summer"], shade) * (1.0 - turn) + autumn * turn
        young = 1.0
        if spring:
            colour = colour + (BUD - colour) * float(curve(t, CHILL))
            young = float(curve(t, YOUNG))
        out = img.copy()  # a leaf on a hole's rim lets that much of the sky through
        cover = young * (1.0 - self.opening[on])
        out[on] = img[on] + (colour - img[on]) * cover[:, None]
        return out, on

    def strand_leaves(self, img: np.ndarray, t: float, foliage: float, turn: float):
        # the strands empty from their tips up, a run of leaves at a time, before the crown does
        d = self.strands
        col = sway(d, self.strand_top, self.wind(t - SWAY_LAG), SWAY_LEAVES)
        left = (d["fall"] < leaves_kept(foliage, t % LOOP > SPRING_FROM)) & (col >= 0) & (col < W)
        row, col, shade = d["y"][left], col[left], self.strand_shade[left]
        summer, autumn = ramp(STRANDS["summer"], shade), ramp(STRANDS["autumn"], shade)
        leaf = summer + (autumn - summer) * turn + d["tint"][left] * tint_scale(turn)
        img[row, col] += (leaf - img[row, col]) * opacity(d["alpha"][left], turn)[:, None]
        on = np.zeros((H, W), bool)
        on[row, col] = True
        return img, on

    def limbs_through_leaves(self, img: np.ndarray, t: float, foliage: float, leafy: np.ndarray):
        # as the leaves thin, limbs and twigs show through wherever no clump hangs in front,
        # shaded and see-through just as where they are bare
        bare = np.clip((0.97 - foliage) / 0.45, 0.0, 1.0)
        if bare > 0:
            wood = self.wood_seen(t) * (leafy & (self.front < bare))
            tint = self.tone(WOOD) * self.wood_tone[..., None]
            img = img + (tint - img) * wood[..., None]
        return img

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
        # the seat's shadow on the meadow: three rows, sharp on the left and fading out on
        # the right, from the seat's middle; it dims the grass by nearly half, the snow less
        top, bottom, start, fade, end = SEAT_SHADOW
        across = np.clip(x - (cx + start), 0.0, 1.0)
        across = across * np.clip((cx + end - x) / (end - fade), 0.0, 1.0)
        shadow = across * ((y >= top) & (y <= bottom) & self.land)
        cover = self.snow_cover(t)
        snowy = 0.0 if cover is None else cover[..., None]
        dim = SEAT_DIM[0] + (SEAT_DIM[1] - SEAT_DIM[0]) * snowy
        img = img * (1.0 - (1.0 - dim) * shadow[..., None])
        snow = keyed(t, SNOW)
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
        # five beats a second; the sixth of a turn keeps video frames off the moment the
        # wings change, where rounding alone would decide
        open_wings = math.sin(TAU * 5.0 * (t % LOOP) + TAU / 12) > 0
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
