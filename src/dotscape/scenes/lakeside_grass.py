"""The lakeside's meadow: grass lit dot by dot as measured, the tree's shade, and snow.

The grass takes its light from three measured maps: summer's, the bare tree's and winter's
first grey light. As the leaves fall, each dot turns from its summer light to its bare
light at its own measured moment; in spring the shade comes back in the order it left.
Snow settles and melts dot by dot, and lies as white, as measured. Where the original's
caption hides the meadow, the grass and the snow are the scene's own: the summer sun and
the snow's times as measured patch by patch, with noise for the blades and the drifts.
"""

from __future__ import annotations

import numpy as np

from ..cells import lookup, polygon, rank
from ..noise import fbm, hash2
from .lakeside_colour import ramp, rgb, seasons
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
from .lakeside_time import LOOP, TICK, curve, keyed

F32 = np.float32
TOP = 122  # first row of the measured grass
CAPTION = (148, 95)  # the original's caption hides the rows from this one, to this column

# fmt: off
GOLDEN = ((9.0, 0), (12.4, 1), (15.1, 1), (15.3, 0))  # the grass turns deeper gold as leaves fall
FALLEN = ((9.0, 0), (12.6, 1), (13.0, 1), (14.0, 0.45), (14.6, 0.3), (15.2, 0))  # leaves in grass
LEAF_LITTER = 0.1  # share of the meadow they cover once all are down
# winter's grey light dims the grass a little before it reaches the water
GRASS_DIM = ((12.2, 0), (13.6, 1), (19.3, 1), (20.4, 0))
FALL_SPAN = (7.0, 17.0)  # the measured turns rule the grass between these seconds
GRASS_FADE = 1.0  # seconds over which a dot of grass turns to its bare light, half way at its turn
TURNS_FROM = 8.0  # the turn times count tenths of a second from here
WINTER_LIGHT = (12.5, 13.0)  # the bare light gives way to winter's between these seconds
# how far the shade under the tree reaches from its middle (1 = summer's outline)
SHADE = ((8.0, 1.2), (8.3, 0.84), (8.6, 0.63), (9.0, 0.56), (9.5, 0.5), (10.0, 0.42),
         (10.5, 0.34), (11.0, 0.27), (11.5, 0.2), (12.0, 0.12), (12.5, 0.03), (12.9, 0.02),
         (13.1, 0.0), (19.7, 0.0), (19.8, 0.25), (20.0, 0.33), (20.2, 0.42), (20.4, 0.52),
         (20.6, 0.6), (20.8, 0.85), (20.95, 1.2))  # how much of the meadow's shade is left
# where a dot's own snow times were not measured, it is half white between these seconds...
SETTLE = (13.6, 15.05)
THAW = (19.5, 20.65)  # ...and half melted between these, patch by patch as the maps say
SNOW_EDGE = (0.45, 0.4)  # seconds by which a dot's snow comes, and goes, early or late at most
VEIL = 0.42  # fresh snow whitens a dot over this many seconds...
THIN = 0.59  # ...and melting snow thins away over this many
SNOW_STEP, SNOW_FROM = 0.05, (13.3, 19.4)  # the snow maps count 1/20 s from these seconds
# the strip of bank by the water beyond the tree's shadow, sharp edged: how much sun each
# part of it gets, and its outline
BANK_SUN = (
    (1.0, ((56, 100), (77, 100), (77, 121), (72, 121), (70, 123), (56, 124.5))),
    (0.5, ((77, 100), (93, 100), (93, 120), (86, 120), (86, 121), (77, 121))),
    (0.65, ((93, 100), (101, 100), (101, 120), (93, 120))),
    (0.6, ((101, 100), (112, 100), (112, 120), (101, 120))),
    (1.0, ((101, 100), (112, 100), (112, 119), (101, 119))),
)
BANK = seasons((182, 216, 88), (226, 205, 88), (135, 114, 69))
MEADOW = {"summer": ((13, 30, 13), (32, 59, 25), (45, 73, 29), (129, 159, 47), (211, 241, 94)),
          "autumn": ((28, 29, 14), (43, 50, 20), (71, 71, 34), (172, 158, 53), (255, 235, 97)),
          "late": ((38, 36, 15), (60, 57, 27), (94, 84, 47), (164, 140, 47), (255, 227, 92)),
          "fallen": ((80, 52, 18), (130, 84, 26), (190, 128, 42), (235, 178, 62),
                     (252, 206, 82))}
SNOWFIELD = ((175, 189, 221), (204, 218, 241), (224, 239, 252), (244, 250, 253), (272, 274, 275))
SNOW_BANK = rgb(207, 215, 226)  # snow on the tufts along the shore, as measured
SNOW_SHADE = rgb(160, 174, 202)  # snow where the tree's shade comes back to it in spring
GRASS_COLD = np.array((0.75, 0.71, 0.92), np.float32)  # grass in winter's grey light, per channel
# fmt: on


class Grass:
    """The meadow's fixed fields, made once, and how it looks at any moment."""

    def __init__(self, x, y, shore, trunk, grain, seed: int) -> None:
        self.x, self.y, self.shore, self.grain, self.seed = x, y, shore, grain, seed
        # the meadow is all grass; of the near bank above it, only the dots measured as grass
        grassy = y >= TOP
        grassy[BANK_TOP:TOP] = np.array([[mark == "#" for mark in row] for row in BANK_GRASS])
        self.land = grassy & (y >= shore[None, :]) & ~trunk
        self.r2 = hash2(x, y, seed + 4)
        # the dots of grass whose light and snow were measured
        top, left = CAPTION
        self.measured = self.land & (y >= TOP) & ~((y >= top) & (x <= left))
        self.sunlit = self.dapple()
        self.ground_fields(hash2(x, y, seed + 3))
        # tufts of grass stand up from the near bank into the lake, lit as the bank is
        self.tufts = grassy & (y < shore[None, :] + 5)
        self.ground = self.land | (self.tufts & ~trunk)
        # the measured light on each dot of grass, and when it turns as the leaves fall
        self.summer, self.bare, self.winter = (
            self.rows(rows) / 35 for rows in (GRASS_SUMMER, GRASS_BARE, GRASS_WINTER)
        )
        self.turns = TURNS_FROM + self.rows(GRASS_TURNS) * TICK

    def rows(self, rows: tuple[str, ...]) -> np.ndarray:
        """A map of letters for the rows from TOP down, laid on the whole frame."""
        out = np.zeros(self.x.shape, F32)
        out[TOP : TOP + len(rows)] = letters(rows)
        return out

    def dapple(self) -> np.ndarray:
        x, y = self.x, self.y
        # the sun and the shade on the meadow, two dots to a digit, as measured
        meadow = lookup(digits(SUN_MAP) / 9, (x - 0.5) / 2, (y - 122.5) / 2)
        bank = np.zeros(x.shape, F32)
        for share, pts in BANK_SUN:
            bank = np.maximum(bank, share * polygon(x, y, pts).astype(F32))
        # its light changes over a few columns, not from one to the next
        wide = np.pad(bank, ((0, 0), (3, 3)), mode="edge")
        bank = sum(wide[:, i : i + x.shape[1]] for i in range(7)) / 7.0
        return np.clip(np.maximum(meadow, bank), 0.0, 1.0)

    def ground_fields(self, r1: np.ndarray) -> None:
        """Fixed fields that order how shade, snow and thaw spread over the meadow."""
        x, y, s = self.x, self.y, self.seed
        # the order in which the shade leaves the grass, with ragged edges: 0 is the last
        # dot to lose its shade in autumn, and the first to get it back in spring
        order = lookup(digits(SHADE_ORDER), (x - 1.5) / 4, (y - 122.5) / 4)
        order += 2.0 * (fbm(x * 0.6, y * 0.9, s + 47) - 0.5) + 0.3 * (r1 - 0.5)
        self.core = 1.0 - rank(order, self.land)
        # when each dot is half white with snow, and half melted again: the measured time of
        # its patch, give or take a little, so that the snow comes and goes with ragged edges
        early, late = SNOW_EDGE
        self.settles = self.patch_time(SNOW_ARRIVES, SETTLE) + early * (hash2(x, y, s + 48) - 0.5)
        self.melts = self.patch_time(SNOW_MELTS, THAW) + late * (hash2(x, y, s + 49) - 0.5)
        # ...or, where it was measured, the dot's own
        settle, thaw = SNOW_FROM
        self.settles = np.where(
            self.measured, settle + self.rows(SNOW_SETTLES) * SNOW_STEP, self.settles
        )
        self.melts = np.where(self.measured, thaw + self.rows(SNOW_THAWS) * SNOW_STEP, self.melts)
        offset = 3.0 * hash2(x[0], x[0] * 0 + 5, s + 43)[None, :]
        stroke = hash2(x, np.floor(y / 3.0 + offset), s + 44)
        tip = 0.5 - (y / 3.0 + offset) % 1.0  # each blade is lighter towards its tip
        self.blades = 0.3 * (stroke - 0.5) + 0.14 * tip  # short upright blades of grass
        # snow lies white on the open meadow and blue in the hollows, as measured
        level = lookup(digits(DRIFT_LEVELS) / 9, (x - 2) / 5, (y - 118) / 5)
        level = level + 0.2 * (self.grain - 0.5)
        level = np.where(self.measured, self.rows(SNOW_LIGHT) / 35, np.clip(level, 0.0, 1.0))
        self.snowfield = ramp(SNOWFIELD, level)

    def patch_time(self, rows: tuple[str, ...], span: tuple[float, float]) -> np.ndarray:
        """A measured map of times, one digit per 2x2 patch of meadow, read at every dot."""
        start, end = span
        level = lookup(digits(rows) / 9, (self.x - 0.5) / 2, (self.y - 116.5) / 2)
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

    def light(self, t: float, keep: np.ndarray, sunlit: np.ndarray) -> np.ndarray:
        """The light on each dot of grass at ``t``, from 0 in deep shade to 1 in full sun."""
        own = np.clip(sunlit * 0.8 + 0.35 * (self.grain - 0.5) + 0.12 + self.blades, 0.0, 1.0)
        t %= LOOP
        if FALL_SPAN[0] <= t < FALL_SPAN[1]:
            # each dot turns to its bare light at its own moment, then to winter's grey
            bare = np.clip((t - self.turns) / GRASS_FADE + 0.5, 0.0, 1.0)
            start, end = WINTER_LIGHT
            grey = np.clip((t - start) / (end - start), 0.0, 1.0)
            seen = self.summer + (self.bare - self.summer) * bare + (self.winter - self.bare) * grey
        else:
            # the shade comes back where it was in summer, in the order it left
            seen = self.summer + (self.winter - self.summer) * ((1.0 - self.sunlit) * (1.0 - keep))
        return np.where(self.measured, seen, own).astype(F32)

    @staticmethod
    def colour(light: np.ndarray, t: float, turned: float) -> np.ndarray:
        """The grass's colour at ``t`` for each light, ``turned`` of the way from green to gold."""
        green = ramp(MEADOW["summer"], light)
        gold = ramp(MEADOW["autumn"], light)
        deep = keyed(t, GOLDEN)  # it turns a deeper gold as the leaves come down
        if deep > 0:
            gold = gold + (ramp(MEADOW["late"], light) - gold) * deep
        grass = green + (gold - green) * turned
        return grass * (1.0 + (GRASS_COLD - 1.0) * keyed(t, GRASS_DIM))  # dimmed as winter comes

    def draw(self, img: np.ndarray, t: float, turned: float, weights: np.ndarray) -> np.ndarray:
        """The meadow over ``img`` at ``t``.

        ``turned`` is how far the grass has turned from green to gold, and ``weights`` the
        share of each season in the light, which colours the bank.
        """
        # the shade shrinks to its middle as the leaves fall, and grows back in spring
        reach = float(curve(t, SHADE))
        keep = np.clip((reach - self.core) / 0.04 + 0.5, 0.0, 1.0)
        sunlit = 1.0 - (1.0 - self.sunlit) * keep
        light = self.light(t, keep, sunlit)
        grass = self.colour(light, t, turned)
        fallen = keyed(t, FALLEN)
        if fallen > 0:  # the leaves on the ground dim only half as much in winter's light
            dim = keyed(t, GRASS_DIM)
            leafy = ramp(MEADOW["fallen"], light) * (1.0 + (GRASS_COLD - 1.0) * dim / 2)
            grass = np.where((self.r2 < LEAF_LITTER * fallen)[..., None], leafy, grass)
        # the tufts on the near bank are brighter in the sun, and lie in the shade too
        bank = (weights @ BANK).astype(F32) * (0.82 + 0.3 * self.grain[..., None])
        bank = bank * (0.25 + 0.75 * sunlit[..., None])
        ground = np.where(self.tufts[..., None], bank, grass)
        img = np.where(self.ground[..., None], ground, img).astype(F32)
        cover = self.snow_cover(t)
        if cover is not None:
            snow = self.snowfield + (SNOW_SHADE - self.snowfield) * (1.0 - sunlit)[..., None]
            img = img + (snow - img) * (self.land * cover)[..., None]
            img = img + (SNOW_BANK - img) * ((self.ground & ~self.land) * cover)[..., None]
        return img
