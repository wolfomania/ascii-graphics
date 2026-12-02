"""Scene registry."""

from __future__ import annotations

from .base import Scene
from .lakeside import Lakeside

SCENES: dict[str, type[Scene]] = {Lakeside.name: Lakeside}


def get_scene(name: str, seed: int = 7) -> Scene:
    try:
        return SCENES[name](seed=seed)
    except KeyError:
        known = ", ".join(sorted(SCENES))
        raise ValueError(f"unknown scene {name!r}; choose one of: {known}") from None


__all__ = ["SCENES", "Scene", "get_scene"]
