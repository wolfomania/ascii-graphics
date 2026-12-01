"""Scene contract: every scene is a pure function of time."""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Look:
    """How a scene's canvas turns into dots on screen, and what the caption says."""

    pitch: float = 6.0  # screen pixels from one dot centre to the next
    inner: float = 0.345  # dot is fully lit within this distance of its centre (in pitches)
    outer: float = 0.495  # ...and fades to ``gap`` by this distance
    gap: float = 0.0  # brightness left between the dots, as a fraction of the dot
    haze: float = 0.16  # blurred colour added between dots
    bloom: float = 0.55  # glow around bright dots
    dither: float = 0.9  # strength of the palette dither (0 = keep full colour)
    handle: str = "@dotscape"  # credit shown above the stats line


class Scene(ABC):
    """A procedural scene drawn on a low-resolution float RGB canvas.

    Subclasses must keep ``draw`` free of hidden state between frames, so that
    any time ``t`` renders identically whether played live or exported.
    """

    name: str = "scene"
    width: int = 120
    height: int = 144
    look: Look = Look()

    def __init__(self, seed: int = 7) -> None:
        self.seed = seed
        self.stats: dict[str, object] = {}

    @abstractmethod
    def draw(self, t: float) -> np.ndarray:
        """Return an (height, width, 3) float32 image for time ``t`` in seconds."""

    @property
    def loop(self) -> float:
        """Seconds after which the animation repeats (0 = never)."""
        return 0.0

    def caption(self) -> str:
        """The stats line under the handle, built from the last drawn frame."""
        parts = [str(self.stats.get("season", self.name))]
        parts += [f"{k} {v}" for k, v in self.stats.items() if k != "season"][:5]
        return "    ".join(parts)

    @classmethod
    def source_path(cls) -> Path:
        return Path(inspect.getsourcefile(cls) or "")

    @classmethod
    def source_lines(cls) -> list[str]:
        return cls.source_path().read_text(encoding="utf-8").splitlines()
