"""The year as a pure function of time.

Each season holds the stage for ``T_SEASON`` seconds, and neighbouring seasons
cross-fade over ``T_CHANGE`` seconds. ``weights(t)`` always sums to 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .draw import smooth

NAMES = ("spring", "summer", "autumn", "winter")
T_SEASON = 6.0
T_CHANGE = 1.6
LOOP = T_SEASON * len(NAMES)


def weights(t: float) -> np.ndarray:
    """Share of each season in the air at time ``t``: one alone, or two crossing."""
    t = t % LOOP
    k = int(t // T_SEASON) % len(NAMES)
    m = float(smooth((t - k * T_SEASON - (T_SEASON - T_CHANGE)) / T_CHANGE))
    w = np.zeros(len(NAMES), np.float32)
    w[k] += 1.0 - m
    w[(k + 1) % len(NAMES)] += m
    return w


def current(t: float) -> str:
    """Name of the dominant season."""
    return NAMES[int(np.argmax(weights(t)))]


def phase(t: float) -> float:
    """Position within the year in [0, 1)."""
    return (t % LOOP) / LOOP


@dataclass(frozen=True)
class Year:
    """Derived quantities the scene reads instead of raw season weights."""

    spring: float
    summer: float
    autumn: float
    winter: float
    leafage: float  # how much of the canopy is in leaf
    snow: float  # how much snow lies on the ground

    @classmethod
    def at(cls, t: float) -> Year:
        sp, su, au, wi = (float(v) for v in weights(t))
        p = phase(t)
        # Leaves bud through spring, stay all summer, thin out through autumn.
        bud = float(smooth(p / 0.2))
        drop = float(smooth((p - 0.55) / 0.2))
        leafage = bud * (1.0 - drop)
        # Snow settles early in winter and melts as spring arrives.
        settle = float(smooth((p - 0.76) / 0.08))
        melt = float(smooth(p / 0.08)) if p < 0.5 else 0.0
        snow = settle if p >= 0.5 else (1.0 - melt)
        return cls(sp, su, au, wi, leafage, snow)
