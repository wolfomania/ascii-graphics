"""Small vectorised drawing helpers for float RGB canvases (H, W, 3)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

F32 = np.float32
Colour = Sequence[float]


def C(r: float, g: float, b: float) -> np.ndarray:  # noqa: N802 - short name reads like a literal
    """Colour literal."""
    return np.array([r, g, b], F32)


def hexc(code: str) -> np.ndarray:
    return np.array([int(code[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], F32)


def smooth(x: np.ndarray | float) -> np.ndarray:
    """Clamped smoothstep on [0, 1]."""
    x = np.clip(np.asarray(x, F32), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def mix(a: np.ndarray, b: np.ndarray, k: np.ndarray | float) -> np.ndarray:
    """Linear blend. ``k`` may be a scalar or an (H, W) mask."""
    k = np.asarray(k, F32)
    if k.ndim == 2:
        k = k[..., None]
    return a + (b - a) * k


def blend(img: np.ndarray, colour: np.ndarray, alpha: np.ndarray | float) -> np.ndarray:
    """Return ``img`` with ``colour`` laid over it at per-pixel ``alpha``."""
    return mix(img, np.broadcast_to(np.asarray(colour, F32), img.shape), alpha)


def add_glow(img: np.ndarray, colour: Colour, amount: np.ndarray) -> np.ndarray:
    """Additive light, e.g. sun rays and fireflies."""
    return img + np.asarray(colour, F32) * np.asarray(amount, F32)[..., None]


def segment_mask(
    shape: tuple[int, int],
    a: tuple[float, float],
    b: tuple[float, float],
    radius: float,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Boolean mask of a capsule (thick line segment) from ``a`` to ``b``.

    With ``out`` the capsule is OR-ed into that mask instead of a new one, which
    keeps drawing many branches cheap.
    """
    h, w = shape
    x0 = int(max(0, np.floor(min(a[0], b[0]) - radius - 1)))
    x1 = int(min(w, np.ceil(max(a[0], b[0]) + radius + 2)))
    y0 = int(max(0, np.floor(min(a[1], b[1]) - radius - 1)))
    y1 = int(min(h, np.ceil(max(a[1], b[1]) + radius + 2)))
    mask = np.zeros(shape, bool) if out is None else out
    if x0 >= x1 or y0 >= y1:
        return mask
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(F32)
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    length2 = dx * dx + dy * dy
    if length2 < 1e-9:
        u = np.zeros_like(xx)
    else:
        u = np.clip(((xx - ax) * dx + (yy - ay) * dy) / length2, 0.0, 1.0)
    px = ax + u * dx - xx
    py = ay + u * dy - yy
    mask[y0:y1, x0:x1] |= px * px + py * py <= radius * radius
    return mask


def stamp(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Set a filled disc of ``radii[i]`` around each point, in place. Returns ``mask``.

    All points are drawn together: one scatter per pixel offset, not per point.
    """
    h, w = mask.shape
    xi = np.rint(xs).astype(np.intp)
    yi = np.rint(ys).astype(np.intp)
    r2 = np.asarray(radii, F32) ** 2
    reach = int(np.ceil(np.sqrt(r2.max()))) if len(r2) else 0
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            pick = r2 >= dx * dx + dy * dy
            x, y = xi[pick] + dx, yi[pick] + dy
            ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            mask[y[ok], x[ok]] = True
    return mask


def blob_field(
    shape: tuple[int, int], xs: np.ndarray, ys: np.ndarray, radius: float, squash: float = 1.0
) -> np.ndarray:
    """Max over cone-shaped blobs: 1 at each centre, 0 at ``radius`` away."""
    h, w = shape
    field = np.zeros(shape, F32)
    r = int(np.ceil(radius)) + 1
    for cx, cy in zip(xs, ys, strict=True):
        x0, x1 = max(0, int(cx) - r), min(w, int(cx) + r + 1)
        y0, y1 = max(0, int(cy) - r), min(h, int(cy) + r + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(F32)
        cone = 1.0 - np.hypot(xx - cx, (yy - cy) * squash) / radius
        np.maximum(field[y0:y1, x0:x1], cone, out=field[y0:y1, x0:x1])
    return field


def put(img: np.ndarray, x: float, y: float, colour: Colour, alpha: float = 1.0) -> bool:
    """Plot one pixel in place if it is on the canvas. Returns whether it was drawn."""
    xi, yi = int(round(x)), int(round(y))
    h, w, _ = img.shape
    if 0 <= xi < w and 0 <= yi < h:
        img[yi, xi] = img[yi, xi] * (1 - alpha) + np.asarray(colour, F32) * alpha
        return True
    return False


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
