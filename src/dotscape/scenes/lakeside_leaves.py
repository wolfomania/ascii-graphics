"""The willow's leaf crown: its ragged edge, soft sky holes, leaf fall, flutter and fading.

Every function here is pure and vectorised. The scene calls the ones that build fixed fields
once, when it grows the crown; only ``flutter``, ``wander`` and ``withered`` run for every
frame.
"""

from __future__ import annotations

import numpy as np

from ..cells import rank
from ..draw import box_blur
from ..noise import hash2, value2

F32 = np.float32

# fmt: off
# the autumn leaves fade as the tree empties: their colours, as measured dot by dot, at
# each share of the leaves left (ramps like LEAVES in the scene, deepest shade first)
WITHER = (
    (0.05, ((89, 81, 80), (103, 92, 90), (104, 91, 86),
            (117, 102, 92), (120, 106, 96), (158, 163, 160))),
    (0.19, ((77, 68, 64), (98, 85, 81), (112, 86, 76),
            (141, 106, 88), (157, 125, 95), (183, 178, 136))),
    (0.45, ((76, 67, 48), (94, 81, 57), (125, 91, 58),
            (164, 112, 68), (193, 132, 73), (237, 197, 119))),
    (0.72, ((63, 49, 34), (92, 64, 42), (127, 73, 42),
            (170, 98, 53), (214, 126, 61), (244, 192, 109))),
    (0.884, ((51, 30, 17), (82, 42, 24), (124, 57, 28),
             (177, 83, 37), (231, 121, 49), (251, 186, 95))),
    (0.952, ((46, 21, 11), (84, 33, 16), (126, 49, 20),
             (176, 69, 25), (233, 109, 38), (253, 177, 80))),
)
# fmt: on


def layered(x, y, seed, wide, squash=1.0, gain=1.0, count=4):
    """Layered value noise in [0, 1): ``count`` octaves, the widest ``wide`` dots across.

    The pattern is ``squash`` times wider than tall. Each octave is half the size of the one
    before and ``gain`` times as strong, so a gain near 1 keeps the grain of single leaves.
    """
    total, amp, norm = 0.0, 1.0, 0.0
    for k in range(count):
        zoom = 2.0**k / wide
        total = total + amp * value2(x * zoom, y * zoom * squash, seed + 31 * k)
        norm += amp
        amp *= gain
    return (total / norm).astype(F32)


def zscore(field, mask):
    """Shift and scale ``field`` to mean 0 and spread 1 over the dots inside ``mask``."""
    inside = field[mask]
    return ((field - inside.mean()) / inside.std()).astype(F32)


def sky_holes(x, y, gaps, seed, ragged=0.9, soft=3.0):
    """How open to the sky each dot is, from 0 (leaf) to 1 (sky): ragged ellipses, soft rims.

    A gap is (x, row, half width, half height, openness). Half of ``soft`` dots inside the rim a
    dot is as open as the gap, and as far outside it is closed. ``ragged`` pushes the rim in and
    out, in bumps a few dots across.
    """
    rough = ragged * zscore(layered(x, y, seed, 4.5, 1.0, 0.8, 3), np.ones(x.shape, bool))
    opening = np.zeros(x.shape, F32)
    for cx, cy, rx, ry, openness in gaps:
        reach = (1.0 - np.hypot((x - cx) / rx, (y - cy) / ry)) * np.sqrt(rx * ry)
        edge = np.clip(0.5 + (reach + rough) / soft, 0.0, 1.0)
        np.maximum(opening, openness * edge, out=opening)
    return opening


def crown_mask(x, y, edge, opening, seed, reach=7.0, solid=0.97):
    """Dots that hold leaves: above a lower edge that breaks into hanging strands, and not open sky.

    A dot whose ``opening`` is under ``solid`` keeps its leaf, which the scene draws that much
    see-through, so that a hole's rim fades into the leaves round it.
    """
    hang = layered(x, y, seed, 2.5, 0.3, 0.7, 3)  # tall, narrow streaks
    return (y < edge + reach * (hang - 0.5) * 2) & (opening < solid)


def fall_order(x, y, mask, seed, clumpy=0.7):
    """Where each dot stands in a queue, spread evenly over [0, 1].

    Each dot has its own luck, and clumps a few dots across add to it, so that a patch of
    leaves goes together while its dots still go one by one.
    """
    clumps = zscore(layered(x, y, seed, 6.0, 1.0, 0.3, 3), mask)
    dots = zscore(hash2(x, y, seed + 1), mask)
    return rank(clumpy * clumps + dots, mask)


def flutter_rhythm(x, y, seed, rates=(8, 16), power=2.0):
    """Each leaf's own way of turning in the wind: (whole turns a year, phase, signed size).

    Sizes are mostly small and now and then large, by ``power``. Half the leaves catch the
    light as they turn (size above 0), half fall into shade.
    """
    lo, hi = rates
    turns = np.floor(lo + (hi - lo + 1) * hash2(x, y, seed))
    phase = 2 * np.pi * hash2(x, y, seed + 1)
    luck = 2 * hash2(x, y, seed + 2) - 1
    return np.stack([turns, phase, np.sign(luck) * np.abs(luck) ** power]).astype(F32)


def flutter(rhythm, year, rare=0.85):
    """How far each leaf has turned, ``year`` of the way through the loop (0 to 1).

    A leaf turns briefly each time its sine rises above ``rare``: the higher ``rare``, the
    briefer and rarer the turn. Whole turns a year bring every leaf back where it started.
    """
    turns, phase, size = rhythm
    rise = np.sin(2 * np.pi * turns * year + phase)
    return size * np.clip((rise - rare) / (1.0 - rare), 0.0, 1.0)


def wander_levels(x, y, seed, steps):
    """Each leaf's slow wandering in the light: its level, from -1 to 1, at each of ``steps``
    moments a year, and how far, as a share of a step, its moments lag the year's.

    Returned as float32 (steps, *shape) levels and float32 lags in [0, 1).
    """
    levels = np.stack([2.0 * hash2(x, y, seed + k) - 1.0 for k in range(steps)])
    return levels.astype(F32), hash2(x, y, seed + steps).astype(F32)


def wander(levels, lag, year):
    """How far each leaf has wandered in the light, ``year`` of the way through the loop.

    At each of its moments a leaf eases from one level to the next, so that it holds its light
    a while and then shifts. Each leaf keeps its own moments, so they never all shift at once,
    and the levels go round once a year, so the loop joins up.
    """
    steps = levels.shape[0]
    where = year * steps + lag
    step = np.floor(where)
    ease = where - step
    ease = ease * ease * (3.0 - 2.0 * ease)
    k = step.astype(np.int64) % steps
    here = np.take_along_axis(levels, k[None], 0)[0]
    there = np.take_along_axis(levels, ((k + 1) % steps)[None], 0)[0]
    return (here + (there - here) * ease).astype(F32)


def soften(field, keep, radius=3):
    """``field`` with its fine detail, what a box blur ``radius`` dots wide takes away, cut to
    ``keep`` of it, as float32."""
    smooth = box_blur(field, radius)
    return (smooth + keep * (field - smooth)).astype(F32)


def withered(fresh, foliage):
    """The autumn ramp of leaf colours, in 0-255, for the share of leaves left on the tree.

    ``fresh`` is the ramp with every leaf on. Each ramp of WITHER is exact at its own share
    of leaves, and in between the colours are blended.
    """
    shares = [share for share, _ in WITHER] + [1.0]
    ramps = [np.asarray(ramp, F32) for _, ramp in WITHER] + [np.asarray(fresh, F32)]
    where = float(np.interp(foliage, shares, np.arange(len(shares))))
    k = min(int(where), len(shares) - 2)
    return ramps[k] + (ramps[k + 1] - ramps[k]) * (where - k)
