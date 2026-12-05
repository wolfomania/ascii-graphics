"""Spring on the meadow: where the snow goes first, how the wet ground dries, where grass wakes."""

from __future__ import annotations

import numpy as np

from ..cells import rank
from ..noise import fbm, hash2
from .lakeside_colour import ramp

F32 = np.float32

# fmt: off
MELT = (21.1, 24.0)  # seconds at which the first and the last dot of the meadow is half melted
WAKE_DELAY = 1.15  # seconds from a dot's melt to the moment it is half way from dormant to green
WAKE_SPAN = 1.0  # seconds a dot takes to go from dormant to green
FRESH_SPAN = 1.6  # seconds a woken dot keeps its fresh lime tint
WET_SPAN = 1.7  # seconds the ground stays dark after the snow leaves it
WET_DARK = 0.34  # how much of its light wet ground loses
FRESH_TINT = np.array((0.06, 0.05, -0.03), F32)  # added to a dot in the middle of waking
DORMANT = ((22, 23, 13), (44, 44, 22), (72, 68, 33), (118, 106, 50), (170, 154, 80))
MELTWATER = np.array((0.88, 0.96, 1.0), F32)  # the glitter on the wet edge of the snow
# fmt: on


def ease(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def thaw_fields(g) -> tuple[np.ndarray, np.ndarray]:
    """(melts, wake): the second each dot of the meadow is half melted, and half way to green.

    Snow goes first by the water and in the open, last in deep drifts and where the crown's shade
    will fall. The order is a noise field, so the front is ragged and the last patches linger.
    """
    x, y, s = g.x, g.y, g.seed
    depth = np.clip((y - g.shore[None, :]) / 36.0, 0.0, 1.0)  # rows below the shore, 0 to 1
    lump = fbm(x * 0.05, y * 0.085, s + 51)
    stray = hash2(x, y, s + 52) - 0.5
    persist = 0.34 * (1.0 - g.sunlit) + 0.20 * depth + 0.16 * (1.0 - g.level) + 0.30 * lump
    order = rank(persist + 0.10 * stray, g.land)  # 0 first to bare, 1 last
    order = np.where(g.land, order, 0.0)  # the bank's tufts, by the water, go first
    melts = MELT[0] + (MELT[1] - MELT[0]) * ease(order)
    wake = melts + WAKE_DELAY + 0.7 * (fbm(x * 0.08, y * 0.12, s + 53) - 0.5)
    return melts.astype(F32), wake.astype(F32)


def spring_colour(green: np.ndarray, light: np.ndarray, wake: np.ndarray, t: float) -> np.ndarray:
    """The meadow's colour at ``t``: dormant straw, a lime flush as it wakes, then ``green``."""
    age = t - wake
    k = ease(age / WAKE_SPAN + 0.5)[..., None]
    dormant = ramp(DORMANT, light)
    fresh = (ease(1.0 - np.abs(age) / FRESH_SPAN))[..., None] * FRESH_TINT
    return dormant + (green - dormant) * k + fresh


def wetness(melts: np.ndarray, land: np.ndarray, t: float) -> np.ndarray:
    """How wet each dot of the ground is, 0 to 1: it rises as the snow thins, then dries."""
    age = t - melts
    return ease(age / 0.5 + 1.0) * (1.0 - ease(age / WET_SPAN)) * land
