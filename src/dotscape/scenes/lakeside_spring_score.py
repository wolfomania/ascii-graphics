"""The spring score: when each part of the old thaw runs in the 28 s year.

The tables of lakeside, lakeside_sky, lakeside_light and lakeside_grass were written for a 21 s
year whose thaw took 2 s (19 to 21 s). ``warp`` stretches that thaw into the 28 s year, one group
of tracks at a time, so the groups start and end at their own seconds, in the order below.
Seconds before PIVOT keep their time, so summer, autumn and winter do not change.
"""

from __future__ import annotations

import numpy as np

from .lakeside_time import LOOP

LEGACY = 21.0  # seconds in the year the tables were written for
PIVOT = 19.0  # the legacy second where the old thaw begins
# group -> anchors (legacy second, new second); the thaw's first anchor holds until the group's
# own start, the last one is where it is done. PIVOT -> PIVOT and 21 -> LOOP are added.
# fmt: off
SCORE = {
    "sky":    ((19.2, 20.5), (21.0, 25.4)),                 # sky, hills, far shore
    "water":  ((19.6, 22.9), (20.9, 25.8)),                 # the lake's colour
    "shaft":  ((19.5, 24.2), (20.9, 26.8)),                 # shafts of light
    "glare":  ((19.05, 23.6),),                             # sun on the water, to LOOP
    "glints": ((19.25, 22.8), (20.75, 27.0)),               # sparkles
    "snow":   ((19.4, 21.0), (20.75, 23.9)),                # snow on the ground, limbs, seat
    "cold":   ((19.3, 21.4), (20.4, 24.2)),                 # winter light on wood and leaves
    "dim":    ((19.3, 21.4), (20.4, 23.8)),                 # the meadow's winter dimming
    "leaf":   ((18.95, 23.4), (20.9, 26.6)),                # leaves, strands, foliage
}
# fmt: on


def _nodes(group: str) -> tuple[np.ndarray, np.ndarray]:
    head = min(PIVOT, SCORE[group][0][0] - 0.05)
    pts = [(head, head), *SCORE[group], (LEGACY, LOOP)]
    xs, ys = zip(*pts, strict=True)
    return np.array(xs, float), np.array(ys, float)


def warp(group: str, legacy):
    """New second of each legacy second: unchanged before PIVOT, stretched to LOOP at 21 s,
    and shifted by the year's growth after it."""
    legacy = np.asarray(legacy, float)
    xs, ys = _nodes(group)
    inside = np.interp(legacy, xs, ys)
    head = _nodes(group)[0][0]
    out = np.where(
        legacy <= head, legacy, np.where(legacy >= LEGACY, legacy + LOOP - LEGACY, inside)
    )
    return out if out.ndim else float(out)


def unwarp(group: str, now):
    """The legacy second that plays at each new second (the inverse of ``warp``)."""
    now = np.asarray(now, float)
    xs, ys = _nodes(group)
    inside = np.interp(now, ys, xs)
    head = _nodes(group)[0][0]
    out = np.where(now <= head, now, np.where(now >= LOOP, now - LOOP + LEGACY, inside))
    return out if out.ndim else float(out)


def retime(keys, group: str):
    """A table of keyframes, each a tuple that starts with its second, with every second warped."""
    return tuple((float(warp(group, k[0])), *k[1:]) for k in keys)
