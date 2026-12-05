"""Spring in the willow: the sap rises from the trunk along the low limb and down the strands.

Each leaf has its own second of birth. The second grows with the distance from the trunk, so the
leaves come out in a wave that crosses the crown from right to left, and each strand fills from
the limb down to its tip. A willow flowers in catkins, small and pale, as its first leaves come.
So a bare strand takes a pale yellow-green flush with a few cream catkins just ahead of its
leaves, and a leaf is born dim and fresh green, fades in, and ripens to its summer colour.
"""

from __future__ import annotations

import numpy as np

from ..noise import fbm, hash2
from .lakeside_colour import ramp

F32 = np.float32

# fmt: off
TRUNK = (122.0, 56.0)  # where the low limb leaves the trunk: (column, row)
SAP = (23.1, 26.0)  # seconds at which the sap reaches the leaf nearest the trunk and the farthest
REACH = 140.0  # dots from the trunk (rows count 1.5 times) at which the sap arrives last
SLOW = 0.022  # seconds a strand's leaf waits for each row below where its strand hangs
KEEP = 0.35  # share of the old, measured order of the leaves that stays as jitter
SAP_LEAD = 1.1  # seconds before its leaves that a bare strand takes the sap's colour
GROW = 0.55  # seconds a leaf takes to fade in
RIPE = 3.0  # seconds a leaf takes to go from young (62% opaque) to full cover
LIME = np.array((0.05, 0.16, -0.08), F32)  # added to a newborn leaf's colour: fresh, not gold
LIME_SPAN = 2.4  # seconds the lime takes to ripen away
BUD_SPAN = 0.4  # seconds a leaf spends as a grey bud, at 35% strength
FINISH = (26.0, 27.9)  # seconds in which every leaf, whatever its age, finishes ripening
FROND_SAP = ((56, 66, 22), (124, 150, 40), (186, 214, 86))  # a bare strand in the sap: shaded, lit
CATKIN = (226, 232, 168)  # the cream of a catkin
CATKINS = 0.11  # share of a bare strand's dots that are catkins
# fmt: on


def ease(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def sap_time(x, y, seed: int) -> np.ndarray:
    """The second the sap reaches (x, y): late far from the trunk, with a ragged front."""
    r = np.hypot(x - TRUNK[0], 1.5 * (y - TRUNK[1]))
    ragged = fbm(np.asarray(x) * 0.05, np.asarray(y) * 0.09, seed + 61) - 0.5
    return SAP[0] + (SAP[1] - SAP[0]) * np.clip(r / REACH + 0.35 * ragged, 0.0, 1.0)


def crown_returns(x, y, old, seed: int) -> np.ndarray:
    """Each crown dot's birth second; ``old`` is the measured order, kept as jitter."""
    new = sap_time(x, y, seed) + KEEP * (old - 24.9)
    return np.where(np.isfinite(old), new, np.inf).astype(F32)


def strand_returns(x, y, attach, old, seed: int) -> np.ndarray:
    """Each strand leaf's birth second: the sap at its limb, then down the strand."""
    new = sap_time(x, attach, seed) + SLOW * np.maximum(y - attach, 0.0) + KEEP * (old - 24.9)
    return np.minimum(new, 26.9).astype(F32)


def finish(t: float) -> float:
    """0 until FINISH starts, 1 when it ends: how much ripening is done for every leaf."""
    return float(ease((t - FINISH[0]) / (FINISH[1] - FINISH[0])))


def newborn(age, t: float) -> tuple[np.ndarray, np.ndarray]:
    """(lime, bud) shares of a leaf ``age`` seconds old at ``t``, 1 at birth, 0 when ripe."""
    left = 1.0 - finish(t)
    return ease(1.0 - age / LIME_SPAN) * left, ease(1.0 - age / BUD_SPAN) * left


def grow(age) -> np.ndarray:
    """How far a leaf ``age`` seconds old has faded in."""
    return ease(age / GROW)


def cover(age, t: float) -> np.ndarray:
    """How much of what lies behind it a leaf ``age`` seconds old hides at ``t``."""
    return ease(age / GROW) * (0.62 + 0.38 * np.maximum(ease(age / RIPE), finish(t)))


def ripen(colour, bud, age, t: float):
    """(colour, cover) of leaves ``age`` seconds old at ``t``: born a dim fresh green with a
    touch of the grey ``bud``, they fade in and ripen into ``colour``."""
    fresh, grey = newborn(age, t)
    colour = colour + fresh[:, None] * LIME
    return colour + (bud - colour) * (0.35 * grey)[:, None], cover(age, t)


def frond_sap(tone, x, y, seed: int) -> np.ndarray:
    """The colour of each bare strand dot once the sap is in it: pale yellow-green, lighter where
    the dot is lit, and cream where the dot is a catkin."""
    colour = ramp(FROND_SAP, tone)
    catkin = hash2(np.asarray(x), np.asarray(y), seed + 64) < CATKINS
    return np.where(catkin[:, None], np.asarray(CATKIN, F32) / 255, colour).astype(F32)


def frond_colour(plain, sap, when, t: float) -> tuple[np.ndarray, np.ndarray]:
    """Colour and opacity of the bare strands' dots at ``t``: ``plain`` in winter, ``sap`` ahead
    of the leaves, and gone once the leaves are born at ``when``."""
    glow = ease((t - (when - SAP_LEAD)) / 0.8)[:, None]
    gone = ease((t - when - 0.1) / 0.6)
    return plain + (sap - plain) * glow, 0.92 * (1.0 - gone)
