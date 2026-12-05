"""The layers of spring that the lakeside draws between its others.

``Spring`` owns the tables of spring's own layers, made once, and draws each layer in its own
window of the year. It reads what it needs from the scene: its ``water``, ``land``, ``trunk``,
``beams`` and ``grass``, and its ``ring`` and ``wind``.
"""

from __future__ import annotations

import numpy as np

from ..cells import splat
from .lakeside_spring_ducks import swim
from .lakeside_spring_life import DRIP, bloom, drips, mist, mist_tile, plant
from .lakeside_spring_shower import Shower
from .lakeside_time import LOOP

F32 = np.float32

# fmt: off
SPRING = (20.0, LOOP)  # seconds from which the thaw shows, until the year's end
DRIPPING = (20.0, 26.0)  # seconds in which the wet wood drips
DROP = np.array((0.95, 0.55), F32)  # opacity of a falling drop and of its streak
# fmt: on


class Spring:
    """Spring's flowers, mist, drips, ducks, rain and rainbow for one lakeside scene."""

    def __init__(self, scene) -> None:
        self.scene = scene
        height, width = scene.water.shape
        seed = scene.seed
        grass = scene.grass
        kept = ~scene.trunk & ~((scene.YY >= 148) & (scene.XX <= 95))  # no flowers on the trunk
        self.flowers = plant(scene.land, grass.melts, grass.wake, grass.sunlit, seed, kept)
        self.mist_tile = mist_tile(width, seed)
        self.shower = Shower(width, height, scene.water, scene.beams, seed)
        self.width = width

    def mist(self, img: np.ndarray, t: float) -> np.ndarray:
        return mist(img, self.mist_tile, t % LOOP, self.width)

    def blooms(self, img: np.ndarray, t: float) -> np.ndarray:
        if SPRING[0] <= t % LOOP < SPRING[1]:
            self.scene.stats["blooms"] = bloom(img, self.flowers, t % LOOP, self.scene.wind(t))
        return img

    def dripping(self, img: np.ndarray, t: float) -> np.ndarray:
        if not DRIPPING[0] <= t % LOOP < DRIPPING[1]:
            return img
        air, rings = drips(t % LOOP)
        for x, y in air:  # a drop and its streak
            splat(img, [x, x], [y, y - 1.3], np.tile(DRIP, (2, 1)), DROP)
        for x, row, since in rings:
            self.scene.ring(img, x, row, since, 2.5)
        return img

    def ducks(self, img: np.ndarray, t: float) -> np.ndarray:
        if seen := swim(img, t % LOOP):
            self.scene.stats["ducks"] = seen
        return img

    def rainbow(self, img: np.ndarray, t: float) -> np.ndarray:
        self.shower.rainbow(img, t % LOOP)
        return img

    def ripples(self, img: np.ndarray, t: float) -> np.ndarray:
        self.shower.ripples(img, t % LOOP)
        return img

    def rain(self, img: np.ndarray, t: float) -> np.ndarray:
        if falling := self.shower.rain(img, t % LOOP):
            self.scene.stats["rain"] = falling
        return img
