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

from ..cells import along, catmull, line, splat
from ..noise import fbm, hash2, value2
from . import lakeside_leaves as leaves
from . import lakeside_light as sunlight
from .base import Look, Scene
from .lakeside_bare_maps import BARE_STRANDS, BARE_TOP
from .lakeside_colour import ramp, rgb, seasons
from .lakeside_grass import Grass
from .lakeside_maps import (
    CROWN_LIGHT,
    LEAVES_FALL,
    LEAVES_RETURN,
    letters,
)
from .lakeside_sky import FarSide, season_mix
from .lakeside_strands import (
    SPRING_FROM,
    SWAY_BARE,
    SWAY_LAG,
    SWAY_SPAN,
    bare_shown,
    grow_strands,
    gust,
    leaves_kept,
    opacity,
    sway,
    tint_scale,
    veil_colour,
)
from .lakeside_time import LOOP, TAU, TICK, curve, keyed, turns
from .lakeside_wood import (
    FRONT_COVER,
    LIMBS,
    TWIGS,
    bark_light,
    fine_twigs,
    front_wood,
    paint,
    wood_alpha,
    wood_light,
)

F32 = np.float32

W, H = 135, 162
SEASON = 7.0
NAMES = ("summer", "autumn", "winter")


# fmt: off
# ---- the year, as looping (second, amount) keyframes ----------------------------
TURN = ((5.4, 0), (6.8, 1), (15.1, 1), (15.3, 0))  # green to orange; green again under the snow
COLD = ((12.6, 0), (13.6, 1), (19.3, 1), (20.4, 0))  # winter light and grey water
SNOW = ((13.2, 0), (15.0, 1), (19.4, 1), (20.6, 0))  # snow lying on the ground
# before they fall, the crown's leaves take the colours of a tree with only RIPEN's share
# of its leaves left
RIPEN = ((8.3, 1.0), (10.5, 0.85), (15.3, 0.85), (15.4, 1.0))
# in spring the crown's leaves come back dot by dot, as LEAVES_RETURN says; LEAF_OUT is the
# share of them out, which sets how much wood shows through. Young leaves let some light
# through (YOUNG says how much they stop), and the first are a cold dark grey, turning green
# over CHILL
LEAF_OUT = ((17.0, 0.0), (19.05, 0.0), (19.2, 0.04), (19.4, 0.15), (19.6, 0.28), (19.8, 0.49),
            (20.0, 0.73), (20.2, 0.87), (20.4, 0.96), (20.6, 0.99), (20.9, 1.0))
YOUNG = ((17.0, 0.6), (19.4, 0.66), (19.6, 0.69), (19.8, 0.75), (20.0, 0.79), (20.2, 0.84),
         (20.4, 0.89), (20.6, 0.93), (20.8, 0.97), (20.9, 1.0), (21.0, 1.0))
BUD = rgb(48, 60, 64)
CHILL = ((17.0, 1.0), (19.4, 1.0), (19.6, 0.53), (19.8, 0.42), (20.0, 0.27), (20.2, 0.15),
         (20.4, 0.07), (20.6, 0.03), (20.8, 0.0), (21.0, 0.0))
FLURRY = (12.9, 19.9)  # snow falls between these seconds
# the rest are joined by straight lines, not eased
# the crown's leaves fall, and grow back, the given tenths of a second after these
LEAF_DROP, LEAF_RETURN = 8.4, 19.0
# share of the crown's leaves still on, as measured in the original (in spring they come back
# along LEAF_OUT)...
CROWN_FALL = ((0.0, 1.0), (9.6, 1.0), (10.1, 0.89), (11.0, 0.72), (11.5, 0.59), (12.0, 0.45),
              (12.5, 0.3), (13.0, 0.19), (13.5, 0.1), (14.0, 0.05), (14.8, 0.0), (20.9, 0.0))
# ...and of the strands' leaves, which they lose and grow back in step with the bare strands
FOLIAGE = ((9.6, 1.0), (10.1, 0.89), (11.0, 0.72), (12.0, 0.5), (12.8, 0.33), (13.7, 0.21),
           (14.3, 0.1), (15.3, 0.0), (19.0, 0.0), (19.4, 0.13), (19.8, 0.46), (20.2, 0.78),
           (20.6, 0.96), (20.9, 1.0))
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
         (76, 34), (82, 37), (92, 40), (100, 44), (106, 44), (112, 46), (117, 45), (122, 37),
         (135, 37))  # lower edge of the crown of leaves: (x, row)
# sky holes, as (x, row, half width, half height, share of dots open)
GAPS = ((-0.8, 26.7, 13, 6.2, 1), (25.2, 17.7, 3, 3.1, 0.9), (28.8, 24.5, 4.2, 4, 1),
        (103.1, -0.4, 6.3, 3, 1), (93.4, 26, 2.8, 1.5, 0.7), (12.4, 28.4, 1.9, 2.7, 1))
# leaves turning in the wind: how far along the shades at most, and how rarely; the original's
# wilted leaves turn no more than its fresh ones
FLUTTER = (0.45, 0.85)
# and they shift in the light as the breeze moves them: each eases to a new level this many
# times a year, at its own moments, and at most this far along the shades either way, through
# the year; the original's leaves drift apart in shade as they wither through late autumn
WANDER = 18
WANDER_REACH = ((0.0, 0.12), (6.0, 0.12), (7.5, 0.06), (8.0, 0.06), (9.0, 0.15), (10.0, 0.17),
                (10.5, 0.23), (11.5, 0.24), (12.5, 0.3), (15.3, 0.3), (15.4, 0.12))
CROWN_DETAIL = 0.8  # share of the measured light's finest detail that stays put; the rest wanders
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
LAKE_END = 120  # first row below the water, which ends at the shore
BEAMS_FROM = 36  # first row that a shaft of sunlight reaches
ROPES = ((70, 34), (92, 39))  # each rope's knot under the low limb: (column, first row)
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
# the light each dot of every 2x2 block gains or loses, out of 255, whatever its colour: the
# original's dots carry this pattern all over the picture
TEXTURE = ((-5.1, 2.0), (5.4, -2.3))


# ---- colours, sampled from the original -----------------------------------------
GLINT = rgb(235, 252, 240)  # a sparkle on the water (the water's own colours: lakeside_light)
LEAVES = {"summer": ((10, 26, 10), (26, 48, 20), (48, 75, 29), (74, 105, 36), (114, 145, 50),
                     (188, 222, 106)),
          "autumn": ((41, 18, 10), (76, 26, 11), (121, 43, 17), (173, 63, 22),
                     (234, 104, 32), (255, 192, 94))}
STRANDS = {"summer": ((49, 78, 47), (107, 138, 67), (138, 167, 74), (171, 197, 90),
                      (234, 249, 118)),
           "autumn": ((74, 66, 20), (187, 115, 47), (232, 133, 47), (246, 161, 62),
                      (255, 215, 101))}
BARK = ((0, 0, 0), (37, 27, 20), (66, 54, 43), (95, 83, 69), (125, 113, 96))  # black to lit rim
WOOD = seasons((34, 31, 21), (50, 37, 22), (42, 39, 35))  # limbs and twigs, in each season's light
# how much of the sky the fine twigs hide: under the snow they all but vanish until the
# spring leaves hide them anyway
FINE = ((14.1, 0.75), (14.3, 0.45), (14.6, 0.23), (14.9, 0.16), (20.4, 0.16), (20.9, 0.75))
FROND = ((54, 59, 64), (90, 90, 83), (134, 122, 96))  # bare strands: shaded, plain, lit
ROPE = rgb(200, 190, 150)
ROPE_HIDES = 0.75  # how much of what lies behind a rope it hides
ROPE_TWIST = 0.78  # every third row of a rope is a twist in shade, this much as bright
# just above the seat each rope forks into two legs, one dot either side of its line: the rows
# above the seat where the fork begins, and how bright the right leg is, in the rope's shade
FORK = (4, 0.8)
PLANK = (rgb(182, 176, 135), rgb(124, 117, 80), rgb(75, 69, 52))  # top, face, underside
PLANK_FROST = (rgb(195, 196, 204), rgb(137, 128, 117), rgb(87, 81, 77))  # the same in winter
SEAT_SNOW = rgb(202, 208, 219)  # the snow lying along the seat
SNOWY = rgb(236, 243, 250)
FISH = rgb(26, 44, 48)
SEAT_SHADOW = (126, 128, -10.5, 7.0, 11.0)  # rows it covers; where it starts, fades, ends
SEAT_DIM = np.array(((0.56, 0.56, 0.62), (0.86, 0.91, 0.95)), np.float32)  # on grass, on snow
GREEN_LEAF = np.stack([rgb(150, 186, 70), rgb(196, 222, 98), rgb(122, 160, 58)])
GOLD_LEAF = np.stack([rgb(232, 112, 36), rgb(250, 170, 60), rgb(206, 170, 110)])
WINGS = rgb(246, 242, 224)
# fmt: on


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
        self.rand = hash2(np.arange(256)[None, :], np.arange(16)[:, None], seed + 5)
        self.grain = fbm(x * 0.3, y * 0.6, seed + 6)
        self.crown, self.crown_shade, self.opening = self.grow_crown()
        self.strands, self.strand_shade, self.strand_top = self.hang_strands()
        self.limbs, self.twigs = self.grow_wood()
        self.frond = self.bare_fronds()
        self.grass = Grass(x, y, self.shore, self.trunk, self.grain, WATER, seed)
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
        self.texture = (pattern / 255)[..., None]

    @property
    def loop(self) -> float:
        return LOOP

    # ---- fixed shapes, worked out once -----------------------------------------
    def grow_crown(self):
        x, y, s = self.XX, self.YY, self.seed
        opening = leaves.sky_holes(x, y, GAPS, s + 110)  # the sky shows through soft holes
        crown = leaves.crown_mask(x, y, along(CROWN, x[0])[None, :], opening, s + 120)
        shade = np.zeros(x.shape, F32)  # the light on each leaf, dot by dot, as measured
        shade[: len(CROWN_LIGHT)] = leaves.soften(letters(CROWN_LIGHT) / 35, CROWN_DETAIL)
        # when each dot loses its leaf, and when it grows it back, as measured
        self.falls = self.leaf_times(LEAVES_FALL, LEAF_DROP, s + 150)
        self.returns = self.leaf_times(LEAVES_RETURN, LEAF_RETURN, s + 170)
        self.rhythm = leaves.flutter_rhythm(x, y, s + 180)  # how each leaf turns in the wind
        self.levels, self.lag = leaves.wander_levels(x, y, s + 190, WANDER)  # and wanders
        # ``front`` says which clumps hide the wood behind them
        self.front = leaves.fall_order(x, y, np.ones(x.shape, bool), s + 160)
        return crown, shade, opening

    def leaf_times(self, rows: tuple[str, ...], start: float, seed: int) -> np.ndarray:
        """Each crown dot's moment, from a map of tenths of a second after ``start``.

        A hash spreads the moments over the tenth of a second before them, the gap between
        the frames they were read from. Below the map no leaf grows, so its moments never
        come.
        """
        out = np.full(self.XX.shape, np.inf, F32)
        luck = hash2(self.XX[: len(rows)], self.YY[: len(rows)], seed)
        out[: len(rows)] = start + (letters(rows) - luck) * TICK
        return out

    def grow_wood(self) -> tuple[np.ndarray, np.ndarray]:
        x, y = self.XX, self.YY
        bare = ~self.trunk  # the trunk's rim hides where the limbs join it
        width = np.zeros(x.shape, F32)  # each branch's half thickness, where it lies
        limbs, twigs = paint(x, y, LIMBS, width) * bare, paint(x, y, TWIGS, width) * bare
        # the light on the wood and the bark never changes, so it is worked out only once
        wood = np.maximum(limbs, twigs)
        self.wood_mix = wood_alpha(wood, width)
        # here and there a branch passes in front of the leaves, as measured
        self.wood_front = (FRONT_COVER * self.wood_mix * front_wood(H, W)).astype(F32)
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
        # every dot of the bare strands, as measured, and the low limb's row above it, which the
        # wind swings it about
        level = letters(BARE_STRANDS)
        row, x = np.nonzero(level)
        y = row + BARE_TOP
        limb = along([p[:2] for p in LOWER], np.arange(W, dtype=F32))
        return {
            "x": x.astype(F32),
            "y": y.astype(F32),
            "top": np.minimum(limb[x], y).astype(F32),
            "tone": ((level[row, x] - 1) / 34).astype(F32),
        }

    def glint_cells(self) -> dict[str, np.ndarray]:
        # the dots of water a sparkle can light up, and for each season the odds of each dot
        ys, xs = np.nonzero(self.water)
        odds = sunlight.sparkle_odds(xs.astype(F32), ys.astype(F32))
        return {"x": xs, "y": ys, "odds": odds}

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
        return self.textured(img)

    def textured(self, img: np.ndarray) -> np.ndarray:
        """``img`` with the original's 2x2 pattern of light added to its dots, kept in range."""
        return np.clip(img + self.texture, 0.0, 1.0)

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
        img[:WATER] = self.far.sky_and_hills(t, self.mix)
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
        return self.grass.draw(img, t, keyed(t, TURN), self.weights)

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
        crowned = float(curve(t, LEAF_OUT if t % LOOP > SPRING_FROM else CROWN_FALL))
        img, crown = self.crown_leaves(img, t, crowned, leaf_turn(t, crowned))
        img, on = self.strand_leaves(img, t, foliage, turn)
        img = self.wood_over_leaves(img)
        img = self.limbs_through_leaves(img, t, crowned, crown | on)
        return img.astype(F32)

    def crown_leaves(self, img: np.ndarray, t: float, foliage: float, turn: float):
        # each dot drops its leaf, and grows it back in spring, at its own measured moment
        spring = t % LOOP > SPRING_FROM
        on = self.crown & ((t % LOOP >= self.returns) if spring else (t % LOOP < self.falls))
        # now and then a leaf turns, into the light or into shade
        reach, rare = FLUTTER
        turned = reach * leaves.flutter(self.rhythm[:, on], t % LOOP / LOOP, rare)
        wandered = float(curve(t, WANDER_REACH)) * leaves.wander(
            self.levels[:, on], self.lag[on], t % LOOP / LOOP
        )
        shade = self.crown_shade[on] + turned + wandered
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
        col = sway(d, self.strand_top, gust(t), d["gain"], SWAY_SPAN, 1.0)
        left = (d["fall"] < leaves_kept(foliage, t % LOOP > SPRING_FROM)) & (col >= 0) & (col < W)
        row, col, shade = d["y"][left], col[left], self.strand_shade[left]
        summer, autumn = ramp(STRANDS["summer"], shade), ramp(STRANDS["autumn"], shade)
        leaf = summer + (autumn - summer) * turn + d["tint"][left] * tint_scale(turn)
        leaf = veil_colour(leaf, d["veil"][left], turn)  # in summer haze shows through some
        img[row, col] += (leaf - img[row, col]) * opacity(d["alpha"][left], turn)[:, None]
        on = np.zeros((H, W), bool)
        on[row, col] = True
        return img, on

    def wood_over_leaves(self, img: np.ndarray) -> np.ndarray:
        # where the original's branches pass in front of the leaves, they hide them
        tint = self.tone(WOOD) * self.wood_tone[..., None]
        return img + (tint - img) * self.wood_front[..., None]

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
        img = img.copy()
        start, far_leg = FORK
        for kx, ky in ROPES:  # each rope one dot wide, swinging about its knot
            rows = np.arange(ky, cy)
            cols = np.floor(kx + (rows - ky) * math.sin(angle) + 0.5).astype(int)
            shade = np.where(rows % 3 == 0, ROPE_TWIST, 1.0).astype(F32)
            left = rows >= cy - start  # the fork: a leg left of the line from its first row,
            strand = rows <= cy - start  # the strand itself down to that row,
            right = rows > cy - start  # and a leg right of the line below it
            rows = np.concatenate([rows[strand], rows[left], rows[right]])
            cols = np.concatenate([cols[strand], cols[left] - 1, cols[right] + 1])
            legs = np.ones(int(left.sum()), F32), np.full(int(right.sum()), far_leg, F32)
            shade = np.concatenate([shade[strand], *legs])[:, None]
            img[rows, cols] += (ROPE * shade - img[rows, cols]) * ROPE_HIDES
        seat = (np.abs(x - cx) <= half + 0.01) & (y >= cy) & (y < cy + 3)
        face = np.select([y == cy, y == cy + 1], [0, 1], 2)
        snow = keyed(t, SNOW)  # in winter the seat is frosted under its snow
        planks = np.stack(PLANK) + (np.stack(PLANK_FROST) - np.stack(PLANK)) * snow
        img = np.where(seat[..., None], planks[face], img)
        # the seat's shadow on the meadow: three rows, sharp on the left and fading out on
        # the right, from the seat's middle; it dims the grass by nearly half, the snow less
        top, bottom, start, fade, end = SEAT_SHADOW
        across = np.clip(x - (cx + start), 0.0, 1.0)
        across = across * np.clip((cx + end - x) / (end - fade), 0.0, 1.0)
        shadow = across * ((y >= top) & (y <= bottom) & self.land)
        cover = self.grass.snow_cover(t)
        snowy = 0.0 if cover is None else cover[..., None]
        dim = SEAT_DIM[0] + (SEAT_DIM[1] - SEAT_DIM[0]) * snowy
        img = img * (1.0 - (1.0 - dim) * shadow[..., None])
        if snow > 0:
            cap = ((np.abs(x - cx) <= half - 0.5) & (y == cy - 1)).astype(F32)
            img = img + (SEAT_SNOW - img) * (cap * snow)[..., None]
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
