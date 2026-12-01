"""Put a whole frame together: dotted scene, caption overlay, and code panel."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np
import pygame

from ..palette import quantize
from ..scenes.base import Scene
from .codepanel import CodePanel, load_font
from .dots import DotRenderer
from .shape import Outline, Shape
from .tracer import LineTracer

LINES_PER_SECOND = 7.0  # how fast the highlight walks through the executed lines
SCROLL_EASE = 0.75  # per-frame decay of the scroll ease
SCROLL_HISTORY = 16  # frames of history the ease looks back over
MARGIN = 16  # caption inset from the picture edges, in pixels
CLOCK_TOP = 9
HANDLE_UP = 61  # caption rows, measured up from the bottom of the picture
STATS_UP = 38
CLOCK_COLOUR = (236, 252, 236)
HANDLE_COLOUR = (236, 252, 236)
STATS_COLOUR = (194, 207, 199)


def line_at(tape: list[int], t: float) -> int | None:
    """The executed line the highlight sits on at time ``t``."""
    return tape[math.floor(t * LINES_PER_SECOND) % len(tape)] if tape else None


def blink(t: float) -> bool:
    """The status dots are lit for the first half of every second."""
    return t % 1.0 < 0.5


@dataclass(frozen=True)
class FrameOptions:
    cell: float | None = None  # dot pitch in pixels; None = the scene's own
    panel_height: int = 416
    show_code: bool = True
    dither: float | None = None  # None = the scene's own
    handle: str | None = None  # None = the scene's own credit
    fps: int = 30
    shape: Shape = field(default_factory=Shape)


def init_pygame(headless: bool) -> None:
    if headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    pygame.init()


class Compositor:
    """Renders frames for one scene. Call ``frame(t)`` in increasing time order."""

    def __init__(self, scene: Scene, options: FrameOptions | None = None) -> None:
        if not pygame.get_init():
            init_pygame(headless=True)
        self.scene = scene
        self.opt = options or FrameOptions()
        look = scene.look
        pitch = self.opt.cell if self.opt.cell is not None else look.pitch
        self.dither = self.opt.dither if self.opt.dither is not None else look.dither
        self.handle = self.opt.handle if self.opt.handle is not None else look.handle
        self.dots = DotRenderer(
            cell=pitch,
            haze=look.haze,
            bloom=look.bloom,
            inner=look.inner,
            outer=look.outer,
            gap=look.gap,
        )
        self.scene_size = self.dots.size_for(scene.width, scene.height)
        self.outline = Outline(self.opt.shape, (scene.width, scene.height), pitch)
        panel_h = self.opt.panel_height if self.opt.show_code else 0
        self.size = (self.scene_size[0], self.scene_size[1] + panel_h)
        self.tracer = LineTracer(scene.source_path())
        self.panel = (
            CodePanel(scene.source_path().name, scene.source_lines(), (self.size[0], panel_h))
            if self.opt.show_code
            else None
        )
        self.font = load_font(12)
        self.current_line: int | None = None

    def scene_surface(self, t: float) -> pygame.Surface:
        """The dotted scene alone, already cut to its outline."""
        img = self.tracer.run(self.scene.draw, t) if self.panel else self.scene.draw(t)
        if self.dither > 0:
            img = quantize(img, self.dither)
        return self.outline.apply(self.dots.render_surface(img))

    def frame(self, t: float, fps: float | None = None) -> pygame.Surface:
        surf = pygame.Surface(self.size)
        surf.fill(self.opt.shape.background)
        surf.blit(self.scene_surface(t), (0, 0))
        self._caption(surf, t)
        if self.panel:
            tape = self.tracer.tape
            self.current_line = line_at(tape, t)
            if tape:
                self.panel.scroll = self._eased_scroll(tape, t)
            shown_fps = self.opt.fps if fps is None else fps
            panel = self.panel.draw(self.current_line, shown_fps, blink(t))
            surf.blit(panel, (0, self.scene_size[1]))
        return surf

    def _eased_scroll(self, tape: list[int], t: float) -> float:
        # an exponential ease, but computed from recent times rather than carried
        # over from the previous frame, so the panel at time t never depends on
        # which frames were drawn before it
        assert self.panel is not None
        step = 1.0 / self.opt.fps
        weights = [SCROLL_EASE**k for k in range(SCROLL_HISTORY)]
        targets = [self.panel.target(line_at(tape, t - k * step)) for k in range(SCROLL_HISTORY)]
        return sum(w * x for w, x in zip(weights, targets, strict=True)) / sum(weights)

    def _text(self, surf: pygame.Surface, text: str, pos: tuple[int, int], colour) -> None:
        # a thin dark outline keeps the caption readable on snow and on shadow alike
        shadow = self.font.render(text, True, (0, 0, 0))
        for dx, dy in ((1, 1), (-1, 0), (1, 0), (0, 1), (0, -1)):
            surf.blit(shadow, (pos[0] + dx, pos[1] + dy))
        surf.blit(self.font.render(text, True, colour), pos)

    def _caption(self, surf: pygame.Surface, t: float) -> None:
        w, h = self.scene_size
        # a round outline pushes the captions in, clear of the faded corners
        corner = self.opt.shape.margin(self.scene_size, MARGIN)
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
