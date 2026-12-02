"""Colours for the lakeside: one from 0-255 values, one for each season, and ramps."""

from __future__ import annotations

import numpy as np

F32 = np.float32


def rgb(r: float, g: float, b: float) -> np.ndarray:
    return np.array([r, g, b], F32) / 255


def seasons(summer, autumn, winter) -> np.ndarray:
    """One colour per season; each frame mixes them by the weight of each season."""
    return np.stack([rgb(*summer), rgb(*autumn), rgb(*winter)])


def ramp(stops, v: np.ndarray) -> np.ndarray:
    """Colour along evenly spaced stops for values ``v`` in [0, 1]."""
    stops = np.asarray(stops, F32) / 255
    k = np.linspace(0.0, 1.0, len(stops))
    return np.stack([np.interp(v, k, stops[:, c]) for c in range(3)], axis=-1).astype(F32)
