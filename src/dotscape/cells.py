"""Geometry on a canvas of cells: measured profiles, shapes, soft strokes, particles.

Every function takes the canvas's cell coordinates (``x`` and ``y`` grids, as from
``np.mgrid``) or works on an image of shape (height, width, 3), and returns new
arrays, except ``splat``, which blends into the image it is given.
"""

from __future__ import annotations

import numpy as np

F32 = np.float32


def along(points, at) -> np.ndarray:
    """Interpolate a measured profile of (position, value) points at ``at``."""
    pts = sorted(points)
    xs, vs = (np.array(c, F32) for c in zip(*pts, strict=True))
    return np.interp(at, xs, vs).astype(F32)


def rank(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Spread ``values`` evenly over [0, 1] inside ``mask`` (a histogram stretch)."""
    out = np.zeros(values.shape, F32)
    picked = values[mask]
    order = np.argsort(picked, kind="stable")
    ranks = np.empty(len(picked), F32)
    ranks[order] = np.linspace(0.0, 1.0, len(picked), dtype=F32)
    out[mask] = ranks
    return out


def blobs(x: np.ndarray, y: np.ndarray, spots) -> np.ndarray:
    """Sum of soft elliptical spots (x, y, rx, ry, weight)."""
    total = np.zeros(x.shape, F32)
    for cx, cy, rx, ry, k in spots:
        total += k * np.exp(-(((x - cx) / rx) ** 2) - ((y - cy) / ry) ** 2)
    return total


def polygon(x: np.ndarray, y: np.ndarray, pts) -> np.ndarray:
    """Cells inside a polygon (even-odd rule), tested at cell centres."""
    inside = np.zeros(x.shape, bool)
    px, py = x + 0.5, y + 0.5
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1], strict=True):
        if y0 == y1:
            continue
        crosses = (py >= min(y0, y1)) & (py < max(y0, y1))
        at = x0 + (py - y0) * (x1 - x0) / (y1 - y0)
        inside ^= crosses & (px < at)
    return inside


def capsules(x: np.ndarray, y: np.ndarray, pts) -> np.ndarray:
    """Soft coverage of a thick polyline of (x, y, half thickness) points."""
    cover = np.zeros(x.shape, F32)
    for (x0, y0, r0), (x1, y1, r1) in zip(pts, pts[1:], strict=False):
        dx, dy = x1 - x0, y1 - y0
        # a zero-length segment (repeated point) is a round dot at its start
        length2 = max(dx * dx + dy * dy, 1e-12)
        u = np.clip(((x - x0) * dx + (y - y0) * dy) / length2, 0.0, 1.0)
        d = np.hypot(x0 + u * dx - x, y0 + u * dy - y)
        np.maximum(cover, np.clip(r0 + (r1 - r0) * u - d + 0.5, 0.0, 1.0), out=cover)
    return cover


def line(x: np.ndarray, y: np.ndarray, a, b, width: float = 0.5) -> np.ndarray:
    """Soft coverage of a thin straight line from a to b."""
    return capsules(x, y, ((*a, width), (*b, width)))


def catmull(keys, t: float) -> tuple[float, float] | None:
    """Position along a smooth path through (second, x, y) keys; None outside it."""
    if not keys[0][0] <= t <= keys[-1][0]:
        return None
    i = max(k for k in range(len(keys) - 1) if keys[k][0] <= t)
    p0, p1 = keys[max(i - 1, 0)], keys[i]
    p2, p3 = keys[i + 1], keys[min(i + 2, len(keys) - 1)]
    u = (t - p1[0]) / (p2[0] - p1[0])

    def axis(c: int) -> float:
        m1 = (p2[c] - p0[c]) / 2
        m2 = (p3[c] - p1[c]) / 2
        h00, h10 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u
        h01, h11 = -2 * u**3 + 3 * u**2, u**3 - u**2
        return h00 * p1[c] + h10 * m1 + h01 * p2[c] + h11 * m2

    return axis(1), axis(2)


def splat(img: np.ndarray, xs, ys, colour, alpha) -> None:
    """Blend a colour into the cells at (xs, ys) of ``img``, skipping any off the canvas."""
    h, w = img.shape[:2]
    # floor, not truncate: a position in (-1, 0) is off the canvas, not on its edge
    xs = np.floor(np.asarray(xs, np.float64)).astype(np.intp)
    ys = np.floor(np.asarray(ys, np.float64)).astype(np.intp)
    alpha = np.broadcast_to(np.asarray(alpha, F32), xs.shape)
    keep = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h) & (alpha > 0)
    xs, ys, alpha = xs[keep], ys[keep], alpha[keep]
    colour = np.asarray(colour, F32)
    if colour.ndim == 2:
        colour = colour[keep]
    img[ys, xs] += (colour - img[ys, xs]) * alpha[:, None]


def lookup(table: np.ndarray, gx, gy) -> np.ndarray:
    """Bilinear reading of a coarse table (at least 2x2) at fractional (column, row) positions.

    Positions beyond the table's edges read its edge values.
    """
    h, w = table.shape
    gx = np.clip(np.asarray(gx, F32), 0.0, w - 1.0)
    gy = np.clip(np.asarray(gy, F32), 0.0, h - 1.0)
    i = np.minimum(gy.astype(np.intp), h - 2)
    j = np.minimum(gx.astype(np.intp), w - 2)
    fy, fx = gy - i, gx - j
    top = table[i, j] * (1 - fx) + table[i, j + 1] * fx
    bottom = table[i + 1, j] * (1 - fx) + table[i + 1, j + 1] * fx
    return (top * (1 - fy) + bottom * fy).astype(F32)
