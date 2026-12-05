"""A shower in the sun, then a rainbow: rain falls through the shafts of light and rings the lake.

Every streak and every ripple has its own place in a table made once; a frame only moves them
along closed forms of the second ``t``. The rainbow is a faint arc over the far hills.
"""

from __future__ import annotations

import numpy as np

from ..cells import splat
from ..noise import hash2
from .lakeside_colour import rgb
from .lakeside_time import LOOP

F32 = np.float32

# fmt: off
RAIN = (22.8, 27.6)  # seconds at which the shower begins and is over; it peaks as the bow shows
RAIN_IN, RAIN_OUT = 2.4, 2.4  # seconds it takes to build up and to thin out
JOIN_SOFT = 0.12  # share of the build-up over which a streak or a ring eases in as it joins
FIRST_DROPS = 0.45  # how bright the first drops are, against the heaviest rain
BOW = (25.2, 32.4)  # seconds at which the rainbow starts to show and is gone; past LOOP is summer
BOW_IN, BOW_OUT = 2.2, 2.8  # seconds it takes to appear and to fade
STREAKS = 380  # slots for streaks of rain; more of them are used as the shower builds
SLANT = 0.22  # columns a streak moves sideways for each row it falls
FALL = (36.0, 20.0)  # rows a second that a streak falls: at least, and how much more
TRAIL = 4  # dots in a streak at most
RAIN_COLOUR = rgb(238, 247, 255)
LIT = (0.5, 0.45)  # opacity of a streak outside a shaft of light, and what a shaft adds
RINGS = 36  # slots for ripples where drops land
RING_EVERY = (0.9, 0.8)  # seconds between the drops of a slot: at least, and how much more
RING_LIFE = 0.95  # seconds a ripple lasts
RING_COLOUR = rgb(235, 252, 240)
RING_POINTS = 16
WATER_ROWS = (90, 120)  # rows on which the drops land
ARC = (88.0, 134.0, 72.0, 7.0)  # the rainbow's centre column and row, radius and width
ARC_ROWS = (30, 86)  # rows that the rainbow spans: the sky and the far hills
ARC_ALPHA = 0.45  # most that it adds of its colour
BANDS = ((255, 70, 70), (255, 150, 50), (255, 226, 70), (90, 220, 120), (70, 160, 255),
         (120, 100, 235))  # red on the outside, violet inside
# fmt: on


def ease(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def rain_level(t: float) -> float:
    """How hard it rains at ``t``: 0 to 1."""
    return float(
        ease((t - RAIN[0]) / RAIN_IN) * (1.0 - ease((t - (RAIN[1] - RAIN_OUT)) / RAIN_OUT))
    )


def joined(level: float, share: float):
    """How far a streak or a ring that joins the shower at ``share`` has eased in when the shower
    is at ``level``: 0 as the level reaches its share, 1 a little later."""
    return ease((level - share) / JOIN_SOFT)


def brightness(level: float) -> float:
    """How bright a drop is when the shower is at ``level``: the first ones are fainter."""
    return FIRST_DROPS + (1.0 - FIRST_DROPS) * level


def bow_level(t: float) -> float:
    """How much of the rainbow shows at ``t``: 0 to 1. It outlasts the year's end, so the first
    seconds of the next year still have it."""
    t %= LOOP
    if t < BOW[1] - LOOP:
        t += LOOP
    return float(ease((t - BOW[0]) / BOW_IN) * (1.0 - ease((t - (BOW[1] - BOW_OUT)) / BOW_OUT)))


class Shower:
    """The rain's streaks and ripples, and the rainbow's arc, for one canvas."""

    def __init__(self, width: int, height: int, water: np.ndarray, beams: np.ndarray, seed: int):
        self.width, self.height = width, height
        self.water, self.beams = water, beams
        self.seed = seed
        s = seed + 701
        k = np.arange(STREAKS)
        self.x0 = hash2(k, 0, s) * (width + 60) - 20
        self.y0 = hash2(k, 1, s) * (height + 12)
        self.speed = FALL[0] + FALL[1] * hash2(k, 2, s)
        size = hash2(k, 3, s)
        self.length = 3 + (size > 0.5)
        self.join = hash2(k, 4, s)  # the share of the rain at which this slot starts to fall
        r = np.arange(RINGS)
        self.every = RING_EVERY[0] + RING_EVERY[1] * hash2(r, 0, s + 1)
        self.phase = hash2(r, 1, s + 1) * self.every
        self.ring_slot = r
        self.angle = np.linspace(0, 2 * np.pi, RING_POINTS, endpoint=False).astype(F32)
        self.arc = self.arc_bands(width)

    @staticmethod
    def arc_bands(width: int) -> tuple[np.ndarray, np.ndarray]:
        """(colour, opacity) of the rainbow at each dot of its rows, made once."""
        cx, cy, radius, thick = ARC
        top, bottom = ARC_ROWS
        y, x = np.mgrid[top:bottom, 0:width].astype(F32)
        u = np.clip((radius + thick / 2 - np.hypot(x - cx, y - cy)) / thick, 0.0, 1.0)
        band = np.linspace(0, 1, len(BANDS))
        colour = np.stack([np.interp(u, band, np.array(BANDS)[:, c] / 255.0) for c in range(3)], -1)
        edge = np.maximum(np.sin(np.pi * u), 0.0) ** 0.6  # soft at both edges, 0 outside the arc
        return colour.astype(F32), (ARC_ALPHA * edge).astype(F32)

    def rainbow(self, img: np.ndarray, t: float) -> int:
        """Add the rainbow's light to the far hills in ``img``; returns 1 if it shows."""
        level = bow_level(t)
        if level <= 0:
            return 0
        colour, alpha = self.arc
        top, bottom = ARC_ROWS
        img[top:bottom] += colour * (alpha * level)[..., None]
        np.minimum(img[top:bottom], 1.0, out=img[top:bottom])
        return 1

    def ripples(self, img: np.ndarray, t: float) -> int:
        """Draw the rings that the drops make on the water; returns how many there are."""
        level = rain_level(t)
        if level <= 0:
            return 0
        s = t + self.phase
        cycle = np.floor(s / self.every).astype(np.int64)
        age = s - cycle * self.every
        seed = self.seed + 702
        pick = hash2(self.ring_slot, cycle, seed + 3)
        live = (age < RING_LIFE) & (pick < level)
        if not live.any():
            return 0
        slot, cycle, age, pick = self.ring_slot[live], cycle[live], age[live], pick[live]
        cx = 4 + hash2(slot, cycle, seed) * (self.width - 8)
        top, bottom = WATER_ROWS
        cy = top + 3 + hash2(slot, cycle, seed + 1) * (bottom - top - 4)
        u = age / RING_LIFE
        radius = 0.6 + 3.4 * u
        alpha = (1.0 - u) ** 1.2 * 0.7 * brightness(level) * joined(level, pick)
        xs = cx[:, None] + 3.0 * radius[:, None] * np.cos(self.angle)[None, :]
        ys = cy[:, None] + 0.95 * radius[:, None] * np.sin(self.angle)[None, :]
        col = np.clip(np.floor(xs).astype(np.intp), 0, self.width - 1)
        row = np.clip(np.floor(ys).astype(np.intp), 0, self.height - 1)
        on = self.water[row, col]
        splat(img, xs[on], ys[on], RING_COLOUR, np.broadcast_to(alpha[:, None], xs.shape)[on])
        return int(live.sum())

    def rain(self, img: np.ndarray, t: float) -> int:
        """Draw the streaks of rain, brighter in the shafts of light; returns how many fall."""
        level = rain_level(t)
        if level <= 0:
            return 0
        span = self.height + 12
        head_y = (self.y0 + self.speed * t) % span - 6
        head_x = self.x0 + SLANT * head_y
        used = self.join < level  # more slots fall as the shower builds...
        fade = joined(level, self.join)  # ...and each eases in as it joins
        weight = brightness(level)
        for j in range(TRAIL):
            on = used & (self.length > j)
            xs, ys = head_x[on] - SLANT * j, head_y[on] - j
            col, row = np.floor(xs).astype(np.intp), np.floor(ys).astype(np.intp)
            inside = (col >= 0) & (col < self.width) & (row >= 0) & (row < self.height)
            beam = np.zeros(len(xs), F32)
            beam[inside] = self.beams[row[inside], col[inside]]
            alpha = (LIT[0] + LIT[1] * beam) * (1.0 - 0.17 * j) * fade[on] * weight
            splat(img, xs, ys, RAIN_COLOUR, alpha)
        return int(used.sum())
