"""Box blur for float canvases (H, W) or (H, W, C)."""

from __future__ import annotations

import numpy as np

F32 = np.float32


def box_blur(img: np.ndarray, radius: int) -> np.ndarray:
    """Separable box blur with edge clamping. Works on (H, W) or (H, W, C)."""
    if radius <= 0:
        return img.copy()
    out = img.astype(F32)
    for axis in (0, 1):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (radius + 1, radius)
        padded = np.pad(out, pad, mode="edge")
        csum = np.cumsum(padded, axis=axis, dtype=F32)
        n = out.shape[axis]
        hi = np.take(csum, np.arange(2 * radius + 1, 2 * radius + 1 + n), axis=axis)
        lo = np.take(csum, np.arange(0, n), axis=axis)
        out = (hi - lo) / F32(2 * radius + 1)
    return out
