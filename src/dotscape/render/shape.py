"""The outline of the picture: square, or round with corners that fade away."""

from __future__ import annotations

import math
import string
from dataclasses import dataclass

import numpy as np
import pygame

from .dots import cell_index

F32 = np.float32
RGB = tuple[int, int, int]


def parse_colour(text: str) -> RGB:
    """'#1a2b3c', '1a2b3c' or 'black' / 'white' -> (r, g, b)."""
    named = {"black": "000000", "white": "ffffff"}
    code = named.get(text.strip().lower(), text.strip().lstrip("#"))
    if len(code) == 3:
        code = "".join(c * 2 for c in code)
    # int(..., 16) alone would also take signs, spaces and non-ASCII digits
    if len(code) != 6 or any(c not in string.hexdigits for c in code):
        raise ValueError(f"expected a colour like #000000, got {text!r}")
    r, g, b = (int(code[i : i + 2], 16) for i in (0, 2, 4))
    return r, g, b


@dataclass(frozen=True)
class Shape:
    """``round`` cuts the corners off the picture and fades them into ``background``.

    ``corner`` is the corner radius as a fraction of the picture's shorter side
    (0.5 makes the short sides fully round); ``feather`` is how many pixels the
    fade takes. A square shape draws the picture unchanged.
    """

    kind: str = "square"
    corner: float = 0.16
    feather: float = 30.0
    background: RGB = (0, 0, 0)

    def __post_init__(self) -> None:
        if self.kind not in ("square", "round"):
            raise ValueError(f"shape must be 'square' or 'round', not {self.kind!r}")
        if not 0.0 <= self.corner <= 0.5:
            raise ValueError("corner must be between 0 and 0.5")
        if not (math.isfinite(self.feather) and self.feather >= 0):
            raise ValueError("feather must be a finite number that is not negative")

    @property
    def is_round(self) -> bool:
        return self.kind == "round"

    def radius(self, size: tuple[int, int]) -> float:
        return self.corner * min(size)

    def margin(self, size: tuple[int, int], normal: int) -> int:
        """How far from two edges a caption's corner must sit to stay fully visible."""
        if not self.is_round:
            return normal
        r, f = self.radius(size), self.feather
        if r > f:  # on the diagonal of the inner, fully opaque rounded corner
            need = r - (r - f) / math.sqrt(2)
        else:
            need = f
        return max(normal, math.ceil(need) + 2)


def rounded_alpha(xs: np.ndarray, ys: np.ndarray, size: tuple[int, int], shape: Shape):
    """Opacity at points (xs, ys) in pixels: 1 well inside, 0 outside the outline."""
    w, h = size
    r = shape.radius(size)
    qx = np.abs(xs - w / 2) - (w / 2 - r)
    qy = np.abs(ys - h / 2) - (h / 2 - r)
    outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
    d = outside + np.minimum(np.maximum(qx, qy), 0) - r  # signed distance, <0 inside
    k = np.clip(-d / max(shape.feather, 1e-6), 0.0, 1.0)
    return (k * k * (3.0 - 2.0 * k)).astype(F32)


class Outline:
    """Applies a ``Shape`` to rendered dots. Each dot fades as a whole, so the
    edge of a round picture dissolves dot by dot instead of cutting dots in half.
    """

    def __init__(self, shape: Shape, cells: tuple[int, int], pitch: float) -> None:
        self.shape = shape
        self.cells = cells
        self.pitch = pitch
        self._layers: dict[tuple[int, int], tuple[pygame.Surface, pygame.Surface]] = {}

    def alpha(self, size: tuple[int, int]) -> np.ndarray:
        """(height, width) opacity of every screen pixel, constant across each dot."""
        w, h = size
        cx = (cell_index(w, self.cells[0], self.pitch) + 0.5) * self.pitch
        cy = (cell_index(h, self.cells[1], self.pitch) + 0.5) * self.pitch
        return rounded_alpha(cx[None, :], cy[:, None], size, self.shape)

    def _layer(self, size: tuple[int, int]) -> tuple[pygame.Surface, pygame.Surface]:
        if size not in self._layers:
            a = self.alpha(size)[..., None]
            keep = (a * 255 + 0.5).astype(np.uint8).repeat(3, axis=-1)
            back = ((1 - a) * np.array(self.shape.background, F32) + 0.5).astype(np.uint8)
            self._layers[size] = (
                pygame.surfarray.make_surface(keep.swapaxes(0, 1)),
                pygame.surfarray.make_surface(back.swapaxes(0, 1)),
            )
        return self._layers[size]

    def apply(self, surf: pygame.Surface) -> pygame.Surface:
        """picture * alpha + background * (1 - alpha), in place."""
        if not self.shape.is_round:
            return surf
        keep, back = self._layer(surf.get_size())
        surf.blit(keep, (0, 0), special_flags=pygame.BLEND_MULT)
        surf.blit(back, (0, 0), special_flags=pygame.BLEND_ADD)
        return surf
