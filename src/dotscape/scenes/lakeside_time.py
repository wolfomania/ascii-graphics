"""The lakeside's clock and keyframe tracks: one year lasts LOOP seconds.

A track is a sequence of (second, value) keyframes. Every track wraps at LOOP.
"""

from __future__ import annotations

import math

import numpy as np

TAU = 2 * math.pi
LEGACY = 21.0  # seconds in the year the old tables and turn counts were written for
LOOP = 28.0  # seconds in one year
THAW = (
    19.0  # seconds before which the year is exactly the old one; the whole-turn clocks settle after
)
TICK = 0.1  # seconds per step of the maps' times


def keyed(t: float, keys) -> float:
    """Value of a track at second ``t``, eased between keyframes."""
    t %= LOOP
    pts = [(keys[-1][0] - LOOP, keys[-1][1]), *keys, (keys[0][0] + LOOP, keys[0][1])]
    for (t0, v0), (t1, v1) in zip(pts, pts[1:], strict=False):
        if t0 <= t <= t1:
            u = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
            return float(v0 + (v1 - v0) * u * u * (3 - 2 * u))
    return float(keys[0][1])


def curve(t, keys):
    """Value of a track at second ``t``, on straight lines between keyframes."""
    ts = [keys[-1][0] - LOOP, *(k[0] for k in keys), keys[0][0] + LOOP]
    vs = [keys[-1][1], *(k[1] for k in keys), keys[0][1]]
    return np.interp(np.asarray(t) % LOOP, ts, vs)


def settle(t) -> float:
    """0 up to THAW, then eases to 1 at the year's end, with no slope at either end."""
    u = np.clip((np.asarray(t, float) % LOOP - THAW) / (LOOP - THAW), 0.0, 1.0)
    out = u * u * (3.0 - 2.0 * u)
    return out if out.ndim else float(out)


def lag(turns_a_legacy_year: float) -> float:
    """How many turns the 28 s year is short of a whole count when a turn takes what the
    old 21 s year gave it (in -1/2 to 1/2); ``settle`` pays it off after THAW."""
    exact = turns_a_legacy_year * LOOP / LEGACY
    return round(exact) - exact


def turns(t: float, n: float) -> float:
    """Angle in radians of ``n`` turns per LEGACY year: exactly the old angle until THAW, then
    nudged by ``lag(n)`` turns so that the LOOP holds a whole number of them."""
    return n * TAU * (t % LOOP) / LEGACY + TAU * lag(n) * settle(t)
