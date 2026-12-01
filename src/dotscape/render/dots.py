"""Turn a low-resolution image into a grid of glowing round dots."""

from __future__ import annotations

import numpy as np
import pygame

from ..draw import box_blur

F32 = np.float32


def cell_index(n_pixels: int, n_cells: int, pitch: float) -> np.ndarray:
    """For each screen pixel along one axis, the canvas cell it shows."""
    u = (np.arange(n_pixels, dtype=np.float64) + 0.5) / pitch
    return np.minimum(u.astype(np.intp), n_cells - 1)


def dot_offsets(n_pixels: int, pitch: float) -> np.ndarray:
    """Offset of each screen pixel from its dot centre along one axis, in pitches."""
    u = (np.arange(n_pixels, dtype=np.float64) + 0.5) / pitch
    return (u - np.floor(u) - 0.5).astype(F32)


def dot_mask(
    size: tuple[int, int], pitch: float, inner: float, outer: float, gap: float
) -> np.ndarray:
    """(height, width) brightness of a screen of dots ``pitch`` pixels apart.

    1 within ``inner`` of each dot centre, easing down to ``gap`` at ``outer``
    (both measured in pitches), so a fractional pitch still gives round dots.
    """
    w, h = size
    d = np.hypot(dot_offsets(w, pitch)[None, :], dot_offsets(h, pitch)[:, None])
    k = np.clip((outer - d) / max(outer - inner, 1e-6), 0.0, 1.0)
    return (gap + (1.0 - gap) * k * k * (3.0 - 2.0 * k)).astype(F32)


def _to_surface(img: np.ndarray) -> pygame.Surface:
    """(H, W, 3) floats in [0, 1] -> pygame surface of the same pixel size."""
    lo = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return pygame.surfarray.make_surface(lo.swapaxes(0, 1))


class DotRenderer:
    """Draws each pixel of a small image as a dot, with haze and bloom between them.

    ``pitch`` may be fractional (720 / 135 = 5.33 px, say): every screen pixel
    shows the cell it falls in, and the dot mask is computed from its exact
    offset to that cell's centre. ``haze`` lets a little colour bleed into the
    gaps; ``bloom`` makes bright dots glow.
    """

    def __init__(
        self,
        cell: float = 6,
        haze: float = 0.16,
        bloom: float = 0.55,
        inner: float = 0.345,
        outer: float = 0.495,
        gap: float = 0.0,
    ) -> None:
        if cell < 2:
            raise ValueError("cell must be at least 2 pixels")
        self.pitch = float(cell)
        self.haze = haze
        self.bloom = bloom
        self.shape = (inner, outer, gap)
        self._masks: dict[tuple[int, int], pygame.Surface] = {}
        self._index: dict[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray]] = {}

    def size_for(self, w: int, h: int) -> tuple[int, int]:
        """Screen size of a ``w`` x ``h`` canvas."""
        return round(w * self.pitch), round(h * self.pitch)

    def _mask(self, size: tuple[int, int]) -> pygame.Surface:
        if size not in self._masks:
            grey = (dot_mask(size, self.pitch, *self.shape) * 255 + 0.5).astype(np.uint8)
            rgb = np.stack([grey] * 3, axis=-1).swapaxes(0, 1)
            self._masks[size] = pygame.surfarray.make_surface(rgb)
        return self._masks[size]

    def _upscale(self, img: np.ndarray, size: tuple[int, int]) -> pygame.Surface:
        h, w, _ = img.shape
        if float(self.pitch).is_integer():
            return pygame.transform.scale(_to_surface(img), size)
        key = (w, h, *size)
        if key not in self._index:
            self._index[key] = (
                cell_index(size[0], w, self.pitch),
                cell_index(size[1], h, self.pitch),
            )
        ix, iy = self._index[key]
        lo = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        big = lo[iy][:, ix]
        return pygame.surfarray.make_surface(big.swapaxes(0, 1))

    def render_surface(self, img: np.ndarray) -> pygame.Surface:
        """(H, W, 3) floats in [0, 1] -> surface of ``size_for(W, H)`` pixels."""
        h, w, _ = img.shape
        size = self.size_for(w, h)
        dots = self._upscale(img, size)
        dots.blit(self._mask(size), (0, 0), special_flags=pygame.BLEND_MULT)
        if self.haze or self.bloom:
            bright = np.clip(img - 0.62, 0.0, None)
            light = box_blur(img, 1) * self.haze + box_blur(bright, 3) * (self.bloom * 2.5)
            dots.blit(
                pygame.transform.smoothscale(_to_surface(light), size),
                (0, 0),
                special_flags=pygame.BLEND_ADD,
            )
        return dots

    def render(self, img: np.ndarray) -> np.ndarray:
        """Same as ``render_surface`` but returns (height, width, 3) uint8."""
        surf = self.render_surface(img)
        return np.ascontiguousarray(pygame.surfarray.array3d(surf).swapaxes(0, 1))
