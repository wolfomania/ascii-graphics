"""The lakeside's meadow: grass light, the tree's shade, and snow.

Grass light comes from three measured maps: summer, the bare tree, and winter's first grey
light. As the leaves fall, each dot turns from its summer light to its bare light at its own
measured moment. In spring the shade returns in the order it left. Snow settles, melts and
whitens dot by dot as measured. Under the caption, the scene draws its own grass
and snow: summer sun and snow times from 2x2-dot patch maps, with noise for blades and drifts.
"""

from __future__ import annotations

import copy

import numpy as np

from ..cells import lookup, polygon, rank
from ..noise import fbm, hash2
from .lakeside_colour import ramp, rgb
from .lakeside_grass_maps import (
    BANK_GRASS,
    BANK_TOP,
    GRASS_BARE,
    GRASS_SUMMER,
    GRASS_TURNS,
    GRASS_WINTER,
)
from .lakeside_maps import (
    DRIFT_LEVELS,
    SHADE_ORDER,
    SNOW_ARRIVES,
    SNOW_MELTS,
    SUN_MAP,
    digits,
    letters,
)
from .lakeside_snow_maps import SNOW_LIGHT, SNOW_SETTLES, SNOW_THAWS
from .lakeside_spring_ground import MELTWATER, WET_DARK, spring_colour, thaw_fields, wetness
from .lakeside_spring_score import retime
from .lakeside_time import LOOP, TICK, curve, keyed
from .lakeside_time import THAW as UNCHANGED_UNTIL

F32 = np.float32
TOP = 122  # first row of the meadow below the near bank, and of the measured snow
CAPTION = (148, 95)  # under the caption: rows 148 and below, columns 0-95

# fmt: off
GOLDEN = ((9.0, 0), (12.4, 1), (15.1, 1), (15.3, 0))  # weight of the deeper gold as leaves fall
# Fraction (0-1) of LEAF_LITTER lying on the grass.
FALLEN = ((9.0, 0), (12.6, 1), (13.0, 1), (14.0, 0.45), (14.6, 0.3), (15.2, 0))
LEAF_LITTER = 0.1  # largest share of the meadow covered by fallen leaves
# Winter's grey light dims the grass before it greys the water (COLD in lakeside.py).
GRASS_DIM = ((12.2, 0), (13.6, 1), (19.3, 1), (20.4, 0))
FALL_SPAN = (7.0, 17.0)  # seconds in which the measured turns set the grass light
GRASS_FADE = 1.0  # seconds a dot takes to turn to its bare light, half way at its turn time
TURNS_FROM = 8.0  # GRASS_TURNS counts tenths of a second from this second
WINTER_LIGHT = (12.5, 13.0)  # the bare light gives way to winter's between these seconds
# (second, reach) of the tree's shade, measured from its middle (1 = summer's outline).
SHADE = ((8.0, 1.2), (8.3, 0.84), (8.6, 0.63), (9.0, 0.56), (9.5, 0.5), (10.0, 0.42),
         (10.5, 0.34), (11.0, 0.27), (11.5, 0.2), (12.0, 0.12), (12.5, 0.03), (12.9, 0.02),
         (13.1, 0.0), (19.7, 0.0), (19.8, 0.25), (20.0, 0.33), (20.2, 0.42), (20.4, 0.52),
         (20.6, 0.6), (20.8, 0.85), (20.95, 1.2))
# Seconds spanned by patch-map digits 0-9 where a dot's own snow times were not measured:
# SETTLE for half white, THAW for half melted.
SETTLE = (13.6, 15.05)
THAW = (19.5, 20.65)
SNOW_EDGE = (0.45, 0.4)  # (settle, melt) width in seconds of the jitter on a dot's time
VEIL = 0.42  # seconds over which fresh snow whitens a dot
THIN = 0.59  # seconds over which melting snow thins away
SNOW_STEP, SNOW_FROM = 0.05, (13.3, 19.4)  # the snow maps count 1/20 s from these seconds
# Sun on the strip of bank by the water, beyond the tree's shade: for each part, its share of
# full sun and its polygon outline of (x, row) points.
BANK_SUN = (
    (1.0, ((56, 100), (77, 100), (77, 121), (72, 121), (70, 123), (56, 124.5))),
    (0.5, ((77, 100), (93, 100), (93, 120), (86, 120), (86, 121), (77, 121))),
    (0.65, ((93, 100), (101, 100), (101, 120), (93, 120))),
    (0.6, ((101, 100), (112, 100), (112, 120), (101, 120))),
    (1.0, ((101, 100), (112, 100), (112, 119), (101, 119))),
)
MEADOW = {"summer": ((13, 30, 13), (32, 59, 25), (45, 73, 29), (129, 159, 47), (211, 241, 94)),
          "autumn": ((28, 29, 14), (43, 50, 20), (71, 71, 34), (172, 158, 53), (255, 235, 97)),
          "late": ((38, 36, 15), (60, 57, 27), (94, 84, 47), (164, 140, 47), (255, 227, 92)),
          "fallen": ((80, 52, 18), (130, 84, 26), (190, 128, 42), (235, 178, 62),
                     (252, 206, 82))}
SNOWFIELD = ((175, 189, 221), (204, 218, 241), (224, 239, 252), (244, 250, 253), (272, 274, 275))
SNOW_BANK = rgb(207, 215, 226)  # snow on the tufts along the shore, as measured
SNOW_SHADE = rgb(160, 174, 202)  # snow where the tree's shade returns in spring
GRASS_COLD = np.array((0.75, 0.71, 0.92), np.float32)  # per-channel factor in winter's grey light
# fmt: on
GRASS_DIM = retime(GRASS_DIM, "dim")
# the old thaw's shade jumped from 0 to 0.25 in 0.1 s; in spring it grows from nothing behind the
# crown's leaves, which are born from 24.3 to 26.5 s
SHADE = tuple(k for k in SHADE if k[0] < 19.7) + (
    (24.8, 0.0),
    (25.5, 0.05),
    (26.1, 0.22),
    (26.6, 0.4),
    (27.1, 0.65),
    (27.5, 0.95),
    (27.8, 1.2),
)
THIN = 1.3  # seconds over which melting snow thins away (the old thaw's 0.59, stretched)


class Grass:
    """The meadow's fixed fields, made once, and how it looks at any moment."""

    def __init__(self, x, y, shore, trunk, grain, seed: int) -> None:
        self.x, self.y, self.shore, self.grain, self.seed = x, y, shore, grain, seed
        grassy = y >= TOP
        grassy[BANK_TOP:TOP] = np.array([[mark == "#" for mark in row] for row in BANK_GRASS])
        self.land = grassy & (y >= shore[None, :]) & ~trunk  # grass below the shore line
        self.ground = grassy & ~trunk  # land plus the bank's tufts above the shore line
        self.r2 = hash2(x, y, seed + 4)
        # lit: dots with measured light, bank and meadow; measured: dots with measured snow.
        top, left = CAPTION
        self.lit = self.ground & ~((y >= top) & (x <= left))
        self.measured = self.lit & (y >= TOP)
        self.sunlit = self.dapple()
        self.ground_fields(hash2(x, y, seed + 3))
        # The lights run from 0 to 1; the turn times are in seconds.
        self.summer, self.bare, self.winter = (
            self.rows(rows, BANK_TOP) / 35 for rows in (GRASS_SUMMER, GRASS_BARE, GRASS_WINTER)
        )
        self.turns = TURNS_FROM + self.rows(GRASS_TURNS, BANK_TOP) * TICK
        self._low: Grass | None = None  # the meadow cut to its rows, made on the first draw

    def rows(self, rows: tuple[str, ...], top: int = TOP) -> np.ndarray:
        """A letter map laid on a frame-sized array of zeros, its first row at row ``top``."""
        out = np.zeros(self.x.shape, F32)
        out[top : top + len(rows)] = letters(rows)
        return out

    def dapple(self) -> np.ndarray:
        x, y = self.x, self.y
        # Sun and shade on the meadow from SUN_MAP, one digit per 2x2 dots.
        meadow = lookup(digits(SUN_MAP) / 9, (x - 0.5) / 2, (y - 122.5) / 2)
        bank = np.zeros(x.shape, F32)
        for share, pts in BANK_SUN:
            bank = np.maximum(bank, share * polygon(x, y, pts).astype(F32))
        wide = np.pad(bank, ((0, 0), (3, 3)), mode="edge")
        bank = sum(wide[:, i : i + x.shape[1]] for i in range(7)) / 7.0
        return np.clip(np.maximum(meadow, bank), 0.0, 1.0)

    def ground_fields(self, r1: np.ndarray) -> None:
        """Fixed fields that order how shade, snow and thaw spread over the meadow."""
        x, y, s = self.x, self.y, self.seed
        # The order in which the shade leaves the grass, with ragged edges. core is 0 for the
        # last dot to lose its shade in autumn and the first to regain it in spring.
        order = lookup(digits(SHADE_ORDER), (x - 1.5) / 4, (y - 122.5) / 4)
        order += 2.0 * (fbm(x * 0.6, y * 0.9, s + 47) - 0.5) + 0.3 * (r1 - 0.5)
        self.core = 1.0 - rank(order, self.land)
        # Seconds at which each dot is half white (settles) and half melted (melts): measured
        # per dot where available, else the time of its patch plus jitter.
        early, late = SNOW_EDGE
        self.settles = self.patch_time(SNOW_ARRIVES, SETTLE) + early * (hash2(x, y, s + 48) - 0.5)
        self.melts = self.patch_time(SNOW_MELTS, THAW) + late * (hash2(x, y, s + 49) - 0.5)
        settle, thaw = SNOW_FROM
        self.settles = np.where(
            self.measured, settle + self.rows(SNOW_SETTLES) * SNOW_STEP, self.settles
        )
        self.melts = np.where(self.measured, thaw + self.rows(SNOW_THAWS) * SNOW_STEP, self.melts)
        offset = 3.0 * hash2(x[0], x[0] * 0 + 5, s + 43)[None, :]
        stroke = hash2(x, np.floor(y / 3.0 + offset), s + 44)
        tip = 0.5 - (y / 3.0 + offset) % 1.0  # each blade is lighter towards its tip
        self.blades = 0.3 * (stroke - 0.5) + 0.14 * tip  # upright blades 3 rows tall
        # Snow level from 0 (blue, in the hollows) to 1 (white, on the open meadow), as measured.
        level = lookup(digits(DRIFT_LEVELS) / 9, (x - 2) / 5, (y - 118) / 5)
        level = level + 0.2 * (self.grain - 0.5)
        level = np.where(self.measured, self.rows(SNOW_LIGHT) / 35, np.clip(level, 0.0, 1.0))
        self.level = level.astype(F32)
        self.snowfield = ramp(SNOWFIELD, level)
        self.melts, self.wake = thaw_fields(self)

    def patch_time(self, rows: tuple[str, ...], span: tuple[float, float]) -> np.ndarray:
        """A measured map of times, one digit per 2x2 patch of meadow, read at every dot."""
        start, end = span
        level = lookup(digits(rows) / 9, (self.x - 0.5) / 2, (self.y - 116.5) / 2)
        return (start + (end - start) * level).astype(F32)

    def snow_cover(self, t: float) -> np.ndarray | None:
        """Snow cover at ``t``, from 0 to 1 at each dot; None when the ground is bare.

        The cover is 0.5 at a dot's own settle and melt times. It rises over ``VEIL`` seconds
        and falls over ``THIN`` seconds.
        """
        t %= LOOP
        half = 0.5**0.5  # its square is 0.5
        if SETTLE[0] - SNOW_EDGE[0] - VEIL <= t < 17.0:
            return np.clip(half + (t - self.settles) / VEIL, 0.0, 1.0) ** 2
        if 17.0 <= t < LOOP:
            gone = np.minimum(self.melts + half * THIN, LOOP - 0.05)  # all gone as the year turns
            return np.clip((gone - t) / THIN, 0.0, 1.0) ** 2
        return None

    def light(self, t: float, keep: np.ndarray, sunlit: np.ndarray) -> np.ndarray:
        """The light on each dot of grass at ``t``, from 0 in deep shade to 1 in full sun."""
        own = np.clip(sunlit * 0.8 + 0.35 * (self.grain - 0.5) + 0.12 + self.blades, 0.0, 1.0)
        t %= LOOP
        if FALL_SPAN[0] <= t < FALL_SPAN[1]:
            bare = np.clip((t - self.turns) / GRASS_FADE + 0.5, 0.0, 1.0)
            start, end = WINTER_LIGHT
            grey = np.clip((t - start) / (end - start), 0.0, 1.0)
            seen = self.summer + (self.bare - self.summer) * bare + (self.winter - self.bare) * grey
        else:
            # Shade returns where it was in summer, in the order it left.
            seen = self.summer + (self.winter - self.summer) * ((1.0 - self.sunlit) * (1.0 - keep))
        return np.where(self.lit, seen, own).astype(F32)

    def colour(self, light: np.ndarray, t: float, turned: float) -> np.ndarray:
        """The grass's colour at ``t`` for each light, ``turned`` of the way from green to gold."""
        green = ramp(MEADOW["summer"], light)
        if t % LOOP >= UNCHANGED_UNTIL:  # spring: dormant straw, then a lime flush, then green
            grass = spring_colour(green, light, self.wake, t % LOOP)
            return grass * (1.0 + (GRASS_COLD - 1.0) * keyed(t, GRASS_DIM))
        gold = ramp(MEADOW["autumn"], light)
        deep = keyed(t, GOLDEN)
        if deep > 0:
            gold = gold + (ramp(MEADOW["late"], light) - gold) * deep
        grass = green + (gold - green) * turned
        return grass * (1.0 + (GRASS_COLD - 1.0) * keyed(t, GRASS_DIM))

    def cut(self, top: int) -> Grass:
        """A copy of the meadow that holds only the rows from ``top`` down.

        It paints an image of those rows: every field the size of the canvas is cut to match.
        """
        part = copy.copy(self)
        for name, field in vars(self).items():
            if isinstance(field, np.ndarray) and field.shape[:2] == self.x.shape:
                setattr(part, name, field[top:])
        return part

    def draw(self, img: np.ndarray, t: float, turned: float) -> np.ndarray:
        """The meadow and the near bank over ``img`` at ``t``.

        ``turned`` is how far the grass has turned from green (0) to gold (1). No grass grows
        above ``BANK_TOP``, so only the rows from there down are worked out.
        """
        if self._low is None:
            self._low = self.cut(BANK_TOP)
        out = img.astype(F32)
        out[BANK_TOP:] = self._low.paint(img[BANK_TOP:], t, turned)
        return out

    def paint(self, img: np.ndarray, t: float, turned: float) -> np.ndarray:
        """``draw`` for an image of exactly the rows this meadow holds."""
        reach = float(curve(t, SHADE))
        keep = np.clip((reach - self.core) / 0.04 + 0.5, 0.0, 1.0)
        sunlit = 1.0 - (1.0 - self.sunlit) * keep
        light = self.light(t, keep, sunlit)
        grass = self.colour(light, t, turned)
        fallen = keyed(t, FALLEN)
        if fallen > 0:  # fallen leaves take half of the winter dimming
            dim = keyed(t, GRASS_DIM)
            leafy = ramp(MEADOW["fallen"], light) * (1.0 + (GRASS_COLD - 1.0) * dim / 2)
            grass = np.where((self.r2 < LEAF_LITTER * fallen)[..., None], leafy, grass)
        img = np.where(self.ground[..., None], grass, img).astype(F32)
        cover = self.snow_cover(t)
        if cover is not None:
            snow = self.snowfield + (SNOW_SHADE - self.snowfield) * (1.0 - sunlit)[..., None]
            img = img + (snow - img) * (self.land * cover)[..., None]
            img = img + (SNOW_BANK - img) * ((self.ground & ~self.land) * cover)[..., None]
        if 20.0 <= t % LOOP < 27.9:  # the thaw's wet ground, and the glitter along its edge
            wet = wetness(self.melts, self.land, t % LOOP)
            img = img * (1.0 - WET_DARK * wet)[..., None]
            rows, cols = np.nonzero(wet > 0.25)
            spark = (
                hash2(cols, rows + 17 * int((t % LOOP) * 10), self.seed + 55)
                < 0.07 * wet[rows, cols]
            )
            img[rows[spark], cols[spark]] = MELTWATER
        return img
