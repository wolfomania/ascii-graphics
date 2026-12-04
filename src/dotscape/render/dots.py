"""Turn a low-resolution image into a grid of round dots."""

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

    Brightness is 1 within ``inner`` of each dot centre and eases down to ``gap`` at
    ``outer``. Both distances are in pitches.
    """
    w, h = size
    d = np.hypot(dot_offsets(w, pitch)[None, :], dot_offsets(h, pitch)[:, None])
    k = np.clip((outer - d) / max(outer - inner, 1e-6), 0.0, 1.0)
    return (gap + (1.0 - gap) * k * k * (3.0 - 2.0 * k)).astype(F32)


def _to_surface(img: np.ndarray) -> pygame.Surface:
    """(H, W, 3) floats in [0, 1] -> pygame surface of the same pixel size."""
    lo = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return pygame.surfarray.make_surface(lo.swapaxes(0, 1))


def _blank(size: tuple[int, int]) -> pygame.Surface:
    """An opaque 32-bit surface. Every surface the renderer blends has this format: pygame
    blends surfaces of one 32-bit format on its fast path and any other mix on a slow one."""
    return pygame.Surface(size, 0, 32)


def _pixel_words(img: np.ndarray, surf: pygame.Surface) -> np.ndarray:
    """(H, W, 3) floats in [0, 1] -> (H, W) uint32 pixels in the format of ``surf``."""
    lo = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint32)
    red, green, blue = surf.get_shifts()[:3]
    return (lo[..., 0] << red) | (lo[..., 1] << green) | (lo[..., 2] << blue)


def _pixels(surf: pygame.Surface) -> np.ndarray:
    """The pixels of a 32-bit ``surf`` as a (height, width) uint32 view.

    ``surf`` stays locked, and cannot be blitted, until the view is gone.
    """
    w, h = surf.get_size()
    pixels = np.frombuffer(surf.get_buffer(), np.uint32)
    return pixels.reshape(h, surf.get_pitch() // 4)[:, :w]


def _gather(surf: pygame.Surface, words: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> None:
    """Write ``words[rows][:, columns]`` straight into the pixels of a 32-bit ``surf``."""
    np.take(np.take(words, rows, axis=0), columns, axis=1, out=_pixels(surf), mode="clip")


class DotRenderer:
    """Draws each pixel of a small image as a dot, with haze and bloom.

    ``pitch`` is the dot spacing in screen pixels and may be fractional (720 / 135 = 5.33 px).
    ``haze`` scales the colour that bleeds into the gaps; ``bloom`` scales the glow of bright dots.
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
            mask = _blank(size)
            pygame.surfarray.blit_array(mask, rgb)
            self._masks[size] = mask
        return self._masks[size]

    def _upscale(self, img: np.ndarray, size: tuple[int, int]) -> pygame.Surface:
        """A new surface in which each canvas cell fills the screen pixels it falls on."""
        h, w, _ = img.shape
        if self.pitch.is_integer():
            # pygame's own scaler, which the renderer has always used for a whole pitch. Its
            # fixed-point steps put some cell edges a pixel from where ``cell_index`` puts
            # them, from pitch 18 on a canvas of 135 cells and from pitch 113 on one of 4.
            cells = _blank((w, h))
            _pixels(cells)[:] = _pixel_words(img, cells)
            return pygame.transform.scale(cells, size, _blank(size))
        key = (w, h, *size)
        if key not in self._index:
            self._index[key] = (
                cell_index(size[0], w, self.pitch),
                cell_index(size[1], h, self.pitch),
            )
        ix, iy = self._index[key]
        dots = _blank(size)
        _gather(dots, _pixel_words(img, dots), iy, ix)
        return dots

    def render_surface(self, img: np.ndarray) -> pygame.Surface:
        """(H, W, 3) floats in [0, 1] -> surface of ``size_for(W, H)`` pixels."""
        h, w, _ = img.shape
        size = self.size_for(w, h)
        dots = self._upscale(img, size)
        dots.blit(self._mask(size), (0, 0), special_flags=pygame.BLEND_MULT)
        if self.haze or self.bloom:
            bright = np.clip(img - 0.62, 0.0, None)
            light = box_blur(bright, 3) * (self.bloom * 2.5)
            if self.haze:  # a haze of 0 adds nothing, so its blur is skipped
                light = box_blur(img, 1) * self.haze + light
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
