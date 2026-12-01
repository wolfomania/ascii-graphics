"""Limited palette with ordered (Bayer) dithering.

The scene is painted in continuous float RGB. Quantising it to a small,
hand-built palette through a 4x4 Bayer matrix gives the retro pixel-art look.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

F32 = np.float32
LUT_BITS = 5  # 32 levels per channel -> 32768-entry nearest-colour table
LUT_SIZE = 1 << LUT_BITS

BAYER4 = (
    np.array(
        [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
        dtype=F32,
    )
    + 0.5
) / 16.0

# Ramps from dark to light. Each ramp is a list of hex colours.
RAMPS: dict[str, list[str]] = {
    "ink": ["06080b", "0d1117", "161c24", "222a35", "333d4a"],
    "grass": ["0f2410", "1c3d17", "2d5a1e", "467a26", "66992f", "8cb83c", "b6d65a", "dcef8a"],
    "spring": ["2e5c2a", "4f8a37", "7cbf4a", "a8dc6c", "d2f0a0"],
    "water": ["06222e", "0b3a4a", "125a6a", "1b7f8a", "2ea7a8", "5ccbc0", "a5ece0"],
    "sky": ["2b3a55", "41587a", "5f7fa3", "86a6c4", "b3cde0", "dce9f2"],
    "dusk": ["3a2b4a", "6b4566", "a65f6e", "e08a6e", "f5bd84"],
    "bark": ["120c09", "21150f", "352218", "4d3222", "6b4a31", "8e6a48"],
    "autumn": ["3d1007", "6e1f0a", "a2360e", "d25a14", "ee8a22", "f7b843", "fbe07a"],
    "blossom": ["7a3a5a", "b45a80", "e08aa8", "f5b8cc", "fde2ea"],
    "snow": ["5a6878", "7f8fa2", "a6b5c6", "c9d5e2", "e6edf5", "ffffff"],
    "warm": ["5a3a10", "a8701c", "f0b030", "ffd860", "fff2b0"],
    "stone": ["2a2a2e", "45454c", "66666e", "8a8a92"],
}


def _hex(c: str) -> tuple[float, float, float]:
    return tuple(int(c[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def palette_array() -> np.ndarray:
    """All palette colours as an (N, 3) float32 array in [0, 1]."""
    colours = [_hex(c) for ramp in RAMPS.values() for c in ramp]
    return np.unique(np.array(colours, F32), axis=0)


@lru_cache(maxsize=1)
def nearest_lut() -> tuple[np.ndarray, np.ndarray]:
    """Return (palette, lut) where lut[r, g, b] is the nearest palette index."""
    pal = palette_array()
    levels = (np.arange(LUT_SIZE, dtype=F32) + 0.5) / LUT_SIZE
    r, g, b = np.meshgrid(levels, levels, levels, indexing="ij")
    grid = np.stack([r, g, b], axis=-1).reshape(-1, 1, 3)
    # Weighted RGB distance: green matters most to the eye, blue least.
    weights = np.array([0.30, 0.59, 0.11], F32) * 3.0
    dist = (((grid - pal[None, :, :]) ** 2) * weights).sum(-1)
    lut = dist.argmin(axis=1).astype(np.uint16).reshape(LUT_SIZE, LUT_SIZE, LUT_SIZE)
    return pal, lut


def quantize(img: np.ndarray, strength: float = 0.9) -> np.ndarray:
    """Dither a float RGB image (H, W, 3) onto the palette. Returns float32 RGB."""
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) image, got shape {img.shape}")
    pal, lut = nearest_lut()
    h, w, _ = img.shape
    bayer = np.tile(BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w, None]
    shifted = np.clip(img + (bayer - 0.5) * (strength / LUT_SIZE) * 4.0, 0.0, 0.999)
    q = (shifted * LUT_SIZE).astype(np.intp)
    return pal[lut[q[..., 0], q[..., 1], q[..., 2]]]
