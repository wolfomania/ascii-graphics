"""Turn a low-resolution image into a grid of glowing round dots."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pygame

from ..draw import box_blur

F32 = np.float32


@lru_cache(maxsize=8)
def dot_kernel(cell: int, radius: float = 0.42, feather: float = 0.9) -> np.ndarray:
    """(cell, cell) coverage of one round dot with a soft anti-aliased edge."""
    c = (np.arange(cell, dtype=F32) + 0.5) - cell / 2
    d = np.hypot(c[None, :], c[:, None])
    return np.clip((radius * cell - d) / feather + 0.5, 0.0, 1.0).astype(F32)


def _to_surface(img: np.ndarray) -> pygame.Surface:
    """(H, W, 3) floats in [0, 1] -> pygame surface of the same pixel size."""
    lo = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return pygame.surfarray.make_surface(lo.swapaxes(0, 1))


class DotRenderer:
    """Draws each pixel of a small image as a dot, with haze and bloom between them.

    ``haze`` lets a little colour bleed into the dark gaps so the grid reads as
    one picture; ``bloom`` makes bright dots (sun glints, lanterns) glow. The
    full-resolution work (scaling, masking, adding) runs inside pygame's C code.
    """

    def __init__(self, cell: int = 6, haze: float = 0.16, bloom: float = 0.55) -> None:
        if cell < 2:
            raise ValueError("cell must be at least 2 pixels")
        self.cell = cell
        self.haze = haze
        self.bloom = bloom
        self._masks: dict[tuple[int, int], pygame.Surface] = {}

    def _mask(self, size: tuple[int, int]) -> pygame.Surface:
        if size not in self._masks:
            w, h = size
            k = dot_kernel(self.cell)
            grid = np.tile(k, (h // self.cell, w // self.cell))
            grey = (grid * 255 + 0.5).astype(np.uint8)
            rgb = np.stack([grey] * 3, axis=-1).swapaxes(0, 1)
            self._masks[size] = pygame.surfarray.make_surface(rgb)
        return self._masks[size]

    def render_surface(self, img: np.ndarray) -> pygame.Surface:
        """(H, W, 3) floats in [0, 1] -> surface of (W*cell, H*cell) pixels."""
        h, w, _ = img.shape
        size = (w * self.cell, h * self.cell)
        dots = pygame.transform.scale(_to_surface(img), size)
        dots.blit(self._mask(size), (0, 0), special_flags=pygame.BLEND_MULT)
        bright = np.clip(img - 0.62, 0.0, None)
        light = box_blur(img, 1) * self.haze + box_blur(bright, 3) * (self.bloom * 2.5)
        dots.blit(
            pygame.transform.smoothscale(_to_surface(light), size),
            (0, 0),
            special_flags=pygame.BLEND_ADD,
        )
        return dots

    def render(self, img: np.ndarray) -> np.ndarray:
        """Same as ``render_surface`` but returns (H*cell, W*cell, 3) uint8."""
        surf = self.render_surface(img)
        return np.ascontiguousarray(pygame.surfarray.array3d(surf).swapaxes(0, 1))
