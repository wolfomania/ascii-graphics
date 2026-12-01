"""Scene contract: every scene is a pure function of time."""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class Scene(ABC):
    """A procedural scene drawn on a low-resolution float RGB canvas.

    Subclasses must keep ``draw`` free of hidden state between frames, so that
    any time ``t`` renders identically whether played live or exported.
    """

    name: str = "scene"
    width: int = 120
    height: int = 144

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

    @classmethod
    def source_path(cls) -> Path:
        return Path(inspect.getsourcefile(cls) or "")

    @classmethod
    def source_lines(cls) -> list[str]:
        return cls.source_path().read_text(encoding="utf-8").splitlines()
