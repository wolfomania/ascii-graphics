"""The lakeside's clock and keyframe tracks: one year lasts LOOP seconds.

A track is a sequence of (second, value) keyframes. Every track wraps at LOOP.
"""

from __future__ import annotations

import math

import numpy as np

TAU = 2 * math.pi
LOOP = 21.0  # seconds in one year
TICK = 0.1  # seconds between the original's frames that the maps were read from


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


def turns(t: float, n: float) -> float:
    """Angle in radians that makes ``n`` turns per year; ``n`` must be whole."""
    return n * TAU * (t % LOOP) / LOOP
