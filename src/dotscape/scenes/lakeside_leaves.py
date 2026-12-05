"""The willow's leaf crown: ragged edge, soft sky holes, leaf fall, flutter, wander and fading.

Every function is pure and vectorised. The scene calls the functions that build fixed fields
once, when it grows the crown; only ``flutter``, ``wander`` and ``withered`` run every frame.
"""

from __future__ import annotations

import numpy as np

from ..cells import rank
from ..draw import box_blur
from ..noise import hash2, value2
from .lakeside_time import LEGACY, LOOP, settle

F32 = np.float32

# fmt: off
# (share of leaves left, ramp): the autumn leaves' colours at that share, measured dot by dot.
# A ramp has six (red, green, blue) colours out of 255, deepest shade first, like LEAVES in the
# scene.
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

    The pattern is ``squash`` times wider than tall. Each octave is half the size of the previous
    one and ``gain`` times as strong.
    """
    total, amp, norm = 0.0, 1.0, 0.0
    for k in range(count):
        zoom = 2.0**k / wide
        total = total + amp * value2(x * zoom, y * zoom * squash, seed + 31 * k)
        norm += amp
        amp *= gain
    return (total / norm).astype(F32)


def zscore(field, mask):
    """Shift and scale ``field`` to mean 0 and standard deviation 1 over the dots in ``mask``."""
    inside = field[mask]
    return ((field - inside.mean()) / inside.std()).astype(F32)


def sky_holes(x, y, gaps, seed, ragged=0.9, soft=3.0):
    """How open to the sky each dot is, from 0 (leaf) to 1 (sky): ragged ellipses, soft rims.

    A gap is (x, row, half width, half height, openness). Its rim fades over ``soft`` dots,
    centred on the ellipse's edge. ``ragged`` is the standard deviation, in dots, of the rim's
    displacement, which comes in bumps a few dots across.
    """
    rough = ragged * zscore(layered(x, y, seed, 4.5, 1.0, 0.8, 3), np.ones(x.shape, bool))
    opening = np.zeros(x.shape, F32)
    for cx, cy, rx, ry, openness in gaps:
        reach = (1.0 - np.hypot((x - cx) / rx, (y - cy) / ry)) * np.sqrt(rx * ry)
        edge = np.clip(0.5 + (reach + rough) / soft, 0.0, 1.0)
        np.maximum(opening, openness * edge, out=opening)
    return opening


def crown_mask(x, y, edge, opening, seed, reach=7.0, solid=0.97):
    """Dots that hold leaves: above a lower edge broken into hanging strands, and not open sky.

    A dot whose ``opening`` is under ``solid`` keeps its leaf, which the scene draws that much
    see-through.
    """
    hang = layered(x, y, seed, 2.5, 0.3, 0.7, 3)  # tall, narrow streaks
    return (y < edge + reach * (hang - 0.5) * 2) & (opening < solid)


def fall_order(x, y, mask, seed, clumpy=0.7):
    """Each dot's place in a queue, spread evenly over [0, 1].

    The order mixes a random value per dot with random clumps a few dots across, weighted by
    ``clumpy``.
    """
    clumps = zscore(layered(x, y, seed, 6.0, 1.0, 0.3, 3), mask)
    dots = zscore(hash2(x, y, seed + 1), mask)
    return rank(clumpy * clumps + dots, mask)


def flutter_rhythm(x, y, seed, rates=(8, 16), power=2.0):
    """Each leaf's own way of turning in the wind: (whole turns a year, phase, signed size).

    Sizes lie in [-1, 1) and are mostly small, by ``power``. A positive size catches the light as
    the leaf turns; a negative size falls into shade.
    """
    lo, hi = rates
    turns = np.floor(lo + (hi - lo + 1) * hash2(x, y, seed))
    short = (
        np.round(turns * LOOP / LEGACY) - turns * LOOP / LEGACY
    )  # turns the LOOP lacks of a whole count
    phase = 2 * np.pi * hash2(x, y, seed + 1)
    luck = 2 * hash2(x, y, seed + 2) - 1
    return np.stack([turns, phase, np.sign(luck) * np.abs(luck) ** power, short]).astype(F32)


def flutter(rhythm, second, rare=0.85):
    """How far each leaf has turned, ``second`` seconds into the loop.

    A leaf turns each time its sine rises above ``rare``; a higher ``rare`` makes the turns
    briefer and rarer. Each leaf's turns are those of the old 21 s year until THAW, then settle
    onto a whole count in the loop, so the loop joins up.
    """
    turns, phase, size, short = rhythm
    rise = np.sin(
        2 * np.pi * turns * ((second % LOOP) / LEGACY) + phase + 2 * np.pi * short * settle(second)
    )
    return size * np.clip((rise - rare) / (1.0 - rare), 0.0, 1.0)


def wander_levels(x, y, seed, steps):
    """Each leaf's wandering in the light: its level, from -1 to 1, at each of ``steps`` moments
    a year, and how far its moments lag the year's, as a share of a step.

    Returns float32 levels of shape (steps, *shape) and float32 lags in [0, 1).
    """
    old = min(
        steps, 18
    )  # moments in the old 21 s year keep their seeds, so those seconds are unchanged
    levels = np.stack(
        [2.0 * hash2(x, y, seed + (k if k < old else 100 + k)) - 1.0 for k in range(steps)]
    )
    return levels.astype(F32), hash2(x, y, seed + old).astype(F32)


def wander(levels, lag, year):
    """How far each leaf has wandered in the light, ``year`` of the way through the loop.

    A leaf eases from one level to the next at each of its moments, which ``lag`` offsets per
    leaf. The levels go round once a year, so the loop joins up.
    """
    steps = levels.shape[0]
    where = year * 18 + lag  # eighteen moments an old 21 s year, whose length each moment keeps
    step = np.floor(where)
    ease = where - step
    ease = ease * ease * (3.0 - 2.0 * ease)
    k = step.astype(np.int64) % steps
    here = np.take_along_axis(levels, k[None], 0)[0]
    there = np.take_along_axis(levels, ((k + 1) % steps)[None], 0)[0]
    return (here + (there - here) * ease).astype(F32)


def soften(field, keep, radius=3):
    """``field`` with its fine detail (what a box blur of ``radius`` takes away) scaled by
    ``keep``, as float32."""
    smooth = box_blur(field, radius)
    return (smooth + keep * (field - smooth)).astype(F32)


def withered(fresh, foliage):
    """The autumn ramp of leaf colours, in 0-255, for the share of leaves left on the tree.

    ``fresh`` is the ramp with every leaf on. Each ramp of ``WITHER`` is exact at its own share
    of leaves; between shares the colours are blended.
    """
    shares = [share for share, _ in WITHER] + [1.0]
    ramps = [np.asarray(ramp, F32) for _, ramp in WITHER] + [np.asarray(fresh, F32)]
    where = float(np.interp(foliage, shares, np.arange(len(shares))))
    k = min(int(where), len(shares) - 2)
    return ramps[k] + (ramps[k + 1] - ramps[k]) * (where - k)
