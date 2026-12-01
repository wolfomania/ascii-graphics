"""Put a whole frame together: dotted scene, caption overlay, and code panel."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
import pygame

from ..palette import quantize
from ..scenes.base import Scene
from .codepanel import CodePanel, load_font
from .dots import DotRenderer
from .tracer import LineTracer

LINES_PER_SECOND = 7.0  # how fast the highlight walks through the executed lines
SCROLL_EASE = 0.75  # per-frame decay of the scroll ease
SCROLL_HISTORY = 16  # frames of history the ease looks back over


def line_at(tape: list[int], t: float) -> int | None:
    """The executed line the highlight sits on at time ``t``."""
    return tape[math.floor(t * LINES_PER_SECOND) % len(tape)] if tape else None


@dataclass(frozen=True)
class FrameOptions:
    cell: int = 6
    panel_height: int = 416
    show_code: bool = True
    dither: float = 0.9
    handle: str = "@dotscape"
    fps: int = 30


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
        self.dots = DotRenderer(cell=self.opt.cell)
        self.scene_size = (scene.width * self.opt.cell, scene.height * self.opt.cell)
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
        """The dotted scene alone."""
        img = self.tracer.run(self.scene.draw, t) if self.panel else self.scene.draw(t)
        if self.opt.dither > 0:
            img = quantize(img, self.opt.dither)
        return self.dots.render_surface(img)

    def frame(self, t: float, fps: float | None = None) -> pygame.Surface:
        surf = pygame.Surface(self.size)
        surf.blit(self.scene_surface(t), (0, 0))
        self._caption(surf, t)
        if self.panel:
            tape = self.tracer.tape
            self.current_line = line_at(tape, t)
            if tape:
                self.panel.scroll = self._eased_scroll(tape, t)
            shown_fps = self.opt.fps if fps is None else fps
            surf.blit(self.panel.draw(self.current_line, shown_fps), (0, self.scene_size[1]))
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
        shadow = self.font.render(text, True, (0, 0, 0))
        surf.blit(shadow, (pos[0] + 1, pos[1] + 1))
        surf.blit(self.font.render(text, True, colour), pos)

    def _caption(self, surf: pygame.Surface, t: float) -> None:
        w, h = self.scene_size
        clock = f"● t {t:05.2f}s"
        self._text(surf, clock, (w - self.font.size(clock)[0] - 10, 8), (230, 236, 232))
        stats = self.scene.stats
        parts = [str(stats.get("season", self.scene.name))]
        parts += [f"{k} {v}" for k, v in stats.items() if k != "season"][:5]
        self._text(surf, self.opt.handle, (10, h - 38), (235, 240, 236))
        self._text(surf, "    ".join(parts), (10, h - 20), (200, 210, 204))

    @staticmethod
    def to_array(surf: pygame.Surface) -> np.ndarray:
        """Surface -> (height, width, 3) uint8, row-major for video encoders."""
        return np.ascontiguousarray(pygame.surfarray.pixels3d(surf).swapaxes(0, 1))
