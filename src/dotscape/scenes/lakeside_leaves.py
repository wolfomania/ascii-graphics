"""The willow's leaf crown: clumps from layered noise, soft sky holes, leaf fall in clumps.

Every function here is pure and vectorised. The scene calls the ones that build fixed fields
once, when it grows the crown; only ``flutter`` and ``withered`` run for every frame.
"""

from __future__ import annotations

import numpy as np

from ..cells import rank
from ..noise import hash2, value2

F32 = np.float32

# fmt: off
# how the original spreads its leaves along the ramp of leaf colours, from deepest shade (0)
# to brightest sun (1): the share of leaves (first number) at or below each position (second)
SHADES = ((0.0, 0.0), (0.05, 0.099), (0.1, 0.153), (0.25, 0.27), (0.5, 0.48), (0.75, 0.698),
          (0.9, 0.827), (0.95, 0.883), (1.0, 1.0))
# the autumn leaves fade as the tree empties: their colours, as measured, with a twentieth,
# three tenths and half of the leaves left (ramps like LEAVES in the scene, deepest shade first),
# refitted with the limbs and twigs drawn apart from the leaves
WITHER = ((0.05, ((53, 42, 38), (65, 52, 47), (78, 61, 54), (95, 74, 66),
                  (119, 100, 92), (173, 151, 134))),
          (0.3, ((58, 46, 37), (77, 61, 50), (103, 79, 62), (136, 102, 88),
                 (185, 140, 114), (255, 210, 140))),
          (0.5, ((73, 66, 47), (96, 84, 58), (116, 89, 55), (151, 110, 65),
                 (214, 151, 91), (255, 235, 133))))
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


def leaf_texture(x, y, mask, seed, lit=0.21, speck=0.85, glint=0.23, squash=1.6):
    """Clumps of leaves a few dots across: bright on top, dark underneath, speckled with sun.

    The clumps are ``squash`` times wider than tall, as a willow's leaves hang in layers.
    """
    clumps = zscore(layered(x, y, seed, 5.6, squash, 0.45, 3), mask)
    bumps = layered(x, y, seed + 1, 3.0, squash, 0.5, 2)  # the clumps the light falls on
    sunny = zscore(np.gradient(bumps, axis=0), mask)  # rises going down a bump's sunny flank
    luck = 2 * hash2(x, y, seed + 2) - 1  # one dot's own luck: mostly small, now and then big
    specks = zscore(np.sign(luck) * np.abs(luck) ** 5, mask)
    flash = np.maximum(hash2(x, y, seed + 3) - 0.93, 0.0)  # an odd dot catches the sun
    return zscore(clumps + lit * sunny + speck * specks + glint * zscore(flash, mask), mask)


def shade_of(order):
    """Turn an even spread of leaves over [0, 1] into the spread of shades the original has."""
    keys, shades = zip(*SHADES, strict=True)
    return np.interp(order, keys, shades).astype(F32)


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


def fall_order(x, y, mask, seed, clumpy=0.7, shade=None, lead=1.0):
    """Where each dot stands in the queue to lose its leaf, spread evenly over [0, 1].

    Each dot has its own luck, and clumps a few dots across add to it, so that a patch of
    leaves thins out together while its dots still fall one by one. Given ``shade`` (each
    dot's place on the ramp of leaf colours), leaves in deep shade go first, by ``lead``.
    """
    clumps = zscore(layered(x, y, seed, 6.0, 1.0, 0.3, 3), mask)
    dots = zscore(hash2(x, y, seed + 1), mask)
    order = clumpy * clumps + dots
    if shade is not None:
        order = order - lead * zscore(shade, mask)
    return rank(order, mask)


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
