"""Seeded value noise and fractal noise, vectorised with numpy.

No external noise library: every function is a pure function of its inputs,
so a frame rendered at time ``t`` is always identical for the same seed.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

F32 = np.float32
_MASK32 = np.uint64(0xFFFFFFFF)


def hash2(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    """Hash integer lattice coordinates to floats in [0, 1)."""
    x = np.asarray(ix).astype(np.int64).astype(np.uint64)
    y = np.asarray(iy).astype(np.int64).astype(np.uint64)
    salt = np.uint64((seed * 2654435761) & 0xFFFFFFFF)
    h = (x * np.uint64(374761393) + y * np.uint64(668265263) + salt) & _MASK32
    h = ((h ^ (h >> np.uint64(13))) * np.uint64(1274126177)) & _MASK32
    h = h ^ (h >> np.uint64(16))
    return ((h & np.uint64(0xFFFFFF)).astype(F32)) / F32(16777216.0)


TABLE = 256  # lattice period of the noise; far larger than any canvas feature


@lru_cache(maxsize=64)
def _table(seed: int) -> np.ndarray:
    """Random lattice values for one seed, built once from the integer hash."""
    i = np.arange(TABLE)
    return hash2(i[None, :], i[:, None], seed)


def lattice(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    """Fast table lookup of lattice values (periodic every ``TABLE`` cells)."""
    tab = _table(seed)
    return tab[np.asarray(iy, np.intp) & (TABLE - 1), np.asarray(ix, np.intp) & (TABLE - 1)]


def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * (3.0 - 2.0 * t)


def value2(x: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """Smooth 2D value noise in [0, 1)."""
    x = np.asarray(x, F32)
    y = np.asarray(y, F32)
    x0 = np.floor(x)
    y0 = np.floor(y)
    fx = _fade(x - x0)
    fy = _fade(y - y0)
    a = lattice(x0, y0, seed)
    b = lattice(x0 + 1, y0, seed)
    c = lattice(x0, y0 + 1, seed)
    d = lattice(x0 + 1, y0 + 1, seed)
    top = a + (b - a) * fx
    bottom = c + (d - c) * fx
    return (top + (bottom - top) * fy).astype(F32)


def fbm(x: np.ndarray, y: np.ndarray, seed: int = 0, octaves: int = 4) -> np.ndarray:
    """Fractal Brownian motion: summed octaves of value noise, normalised to [0, 1)."""
    total = np.zeros(np.broadcast(np.asarray(x), np.asarray(y)).shape, F32)
    amp, freq, norm = 1.0, 1.0, 0.0
    for octave in range(octaves):
        total += F32(amp) * value2(np.asarray(x) * freq, np.asarray(y) * freq, seed + octave * 97)
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / F32(norm)


def ridge1(x: np.ndarray, seed: int = 0, octaves: int = 5) -> np.ndarray:
    """1D fractal profile in [0, 1), used for mountain silhouettes."""
    return fbm(x, np.zeros_like(np.asarray(x, F32)), seed, octaves)
