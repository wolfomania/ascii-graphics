"""Put a whole frame together: the dotted scene and its caption overlay."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pygame

from ..scenes.base import Scene
from .dots import DotRenderer
from .shape import Outline, Shape

MARGIN = 16  # caption inset from the picture edges, in pixels
CLOCK_TOP = 9
HANDLE_UP = 61  # caption rows, measured up from the bottom of the picture
STATS_UP = 38
CLOCK_COLOUR = (236, 252, 236)
HANDLE_COLOUR = (236, 252, 236)
STATS_COLOUR = (194, 207, 199)
MONO_FONTS = "dejavusansmono,menlo,consolas,notosansmono,liberationmono,couriernew,monospace"


def blink(t: float) -> bool:
    """The clock's dot is lit for the first half of every second."""
    return t % 1.0 < 0.5


def load_font(size: int) -> pygame.font.Font:
    path = pygame.font.match_font(MONO_FONTS)
    return pygame.font.Font(path, size) if path else pygame.font.Font(None, size + 4)


@dataclass(frozen=True)
class FrameOptions:
    cell: float | None = None  # dot pitch in pixels; None = the scene's own
    handle: str | None = None  # None = the scene's own credit
    shape: Shape = field(default_factory=Shape)


def init_pygame(headless: bool) -> None:
    if headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    pygame.init()


class Compositor:
    """Renders frames for one scene: the dotted picture, cut to its outline, with its caption."""

    def __init__(self, scene: Scene, options: FrameOptions | None = None) -> None:
        if not pygame.get_init():
            init_pygame(headless=True)
        self.scene = scene
        self.opt = options or FrameOptions()
        look = scene.look
        pitch = self.opt.cell if self.opt.cell is not None else look.pitch
        self.handle = self.opt.handle if self.opt.handle is not None else look.handle
        self.dots = DotRenderer(
            cell=pitch,
            haze=look.haze,
            bloom=look.bloom,
            inner=look.inner,
            outer=look.outer,
            gap=look.gap,
        )
        self.size = self.dots.size_for(scene.width, scene.height)
        self.outline = Outline(self.opt.shape, (scene.width, scene.height), pitch)
        self.font = load_font(12)

    def frame(self, t: float) -> pygame.Surface:
        surf = pygame.Surface(self.size)
        surf.fill(self.opt.shape.background)
        surf.blit(self.outline.apply(self.dots.render_surface(self.scene.draw(t))), (0, 0))
        self._caption(surf, t)
        return surf

    def _text(self, surf: pygame.Surface, text: str, pos: tuple[int, int], colour) -> None:
        # a 1-pixel black outline
        shadow = self.font.render(text, True, (0, 0, 0))
        for dx, dy in ((1, 1), (-1, 0), (1, 0), (0, 1), (0, -1)):
            surf.blit(shadow, (pos[0] + dx, pos[1] + dy))
        surf.blit(self.font.render(text, True, colour), pos)

    def _caption(self, surf: pygame.Surface, t: float) -> None:
        w, h = self.size
        # a round outline insets the captions past the faded corners
        corner = self.opt.shape.margin(self.size, MARGIN)
        inset = corner - MARGIN
        clock = ("● " if blink(t) else "") + f"t {t:05.2f}s"
        x = w - corner - self.font.size(clock)[0]
        y = max(CLOCK_TOP + inset, corner) if inset else CLOCK_TOP
        self._text(surf, clock, (x, y), CLOCK_COLOUR)
        self._text(surf, self.handle, (corner, h - HANDLE_UP - inset), HANDLE_COLOUR)
        self._text(surf, self.scene.caption(), (corner, h - STATS_UP - inset), STATS_COLOUR)

    @staticmethod
    def to_array(surf: pygame.Surface) -> np.ndarray:
        """Surface -> (height, width, 3) uint8, row-major for video encoders."""
        return np.ascontiguousarray(pygame.surfarray.pixels3d(surf).swapaxes(0, 1))
