"""The scene works out the layers that cover few dots on those dots alone.

``DenseLakeside`` draws them the way the scene first did, blending the whole frame. The scene's
own versions must match it bit for bit, because the exported video must not change.
"""

import math

import numpy as np
import pytest

from dotscape.noise import hash2
from dotscape.scenes import lakeside as L
from dotscape.scenes.lakeside import H, Lakeside, W
from dotscape.scenes.lakeside_colour import ramp
from dotscape.scenes.lakeside_grass import (
    FALLEN,
    GRASS_COLD,
    GRASS_DIM,
    LEAF_LITTER,
    MEADOW,
    SHADE,
    SNOW_BANK,
    SNOW_SHADE,
)
from dotscape.scenes.lakeside_grass_maps import BANK_TOP
from dotscape.scenes.lakeside_spring_ground import MELTWATER, WET_DARK, wetness
from dotscape.scenes.lakeside_time import LOOP, curve, keyed

F32 = np.float32


class DenseLakeside(Lakeside):
    """The lakeside with the whole-frame blends it started with."""

    def meadow(self, img, t):
        g = self.grass
        reach = float(curve(t, SHADE))
        keep = np.clip((reach - g.core) / 0.04 + 0.5, 0.0, 1.0)
        sunlit = 1.0 - (1.0 - g.sunlit) * keep
        light = g.light(t, keep, sunlit)
        grass = g.colour(light, t, keyed(t, L.TURN))
        fallen = keyed(t, FALLEN)
        if fallen > 0:
            dim = keyed(t, GRASS_DIM)
            leafy = ramp(MEADOW["fallen"], light) * (1.0 + (GRASS_COLD - 1.0) * dim / 2)
            grass = np.where((g.r2 < LEAF_LITTER * fallen)[..., None], leafy, grass)
        img = np.where(g.ground[..., None], grass, img).astype(F32)
        cover = g.snow_cover(t)
        if cover is not None:
            snow = g.snowfield + (SNOW_SHADE - g.snowfield) * (1.0 - sunlit)[..., None]
            img = img + (snow - img) * (g.land * cover)[..., None]
            img = img + (SNOW_BANK - img) * ((g.ground & ~g.land) * cover)[..., None]
        if 20.0 <= t % LOOP < 27.9:  # the thaw's wet ground, and the glitter along its edge
            wet = wetness(g.melts, g.land, t % LOOP)
            img = img * (1.0 - WET_DARK * wet)[..., None]
            rows, cols = np.nonzero(wet > 0.25)
            # the scene paints the rows from BANK_TOP down, and counts the glitter's rows from there
            seed = hash2(cols, rows - BANK_TOP + 17 * int((t % LOOP) * 10), g.seed + 55)
            spark = seed < 0.07 * wet[rows, cols]
            img[rows[spark], cols[spark]] = MELTWATER
        return img

    def tree(self, img, t):
        img = np.where(self.trunk[..., None], self.bark, img)
        img = np.where(self.foot[..., None], img[L.ROOTS], img)  # meadow over the trunk's foot
        img = self.fronds(img, t)
        tint = self.tone(L.WOOD)
        img = img + (tint * self.wood_tone[..., None] - img) * self.wood_seen(t)[..., None]
        snowy = keyed(t, L.SNOW) * 0.14
        if snowy > 0:  # faint snow along the top of each limb
            img = img + (L.SNOWY - img) * self.snow_cap[..., None] * snowy
        return img

    def wood_seen(self, t):
        return np.maximum(self.wood_mix, self.fine * float(curve(t, L.FINE)))

    def wood_over_leaves(self, img):
        tint = self.tone(L.WOOD) * self.wood_tone[..., None]
        return img + (tint - img) * self.wood_front[..., None]

    def limbs_through_leaves(self, img, t, foliage, leafy):
        bare = np.clip((0.97 - foliage) / 0.45, 0.0, 1.0)
        if bare > 0:
            wood = self.wood_seen(t) * (leafy & (self.front < bare))
            tint = self.tone(L.WOOD) * self.wood_tone[..., None]
            img = img + (tint - img) * wood[..., None]
        return img

    def swing(self, img, t):
        x, y = self.XX, self.YY
        sx, sy, half = L.SEAT
        angle = math.radians(L.swing_angle(t))
        reach = sy - (L.ROPES[0][1] + L.ROPES[1][1]) / 2
        cx = sx + reach * math.sin(angle)
        cy = round(sy - reach * (1 - math.cos(angle)))
        img = img.copy()
        start, far_leg = L.FORK
        for kx, ky in L.ROPES:  # each rope one dot wide, swinging about its knot
            rows = np.arange(ky, cy)
            cols = np.floor(kx + (rows - ky) * math.sin(angle) + 0.5).astype(int)
            shade = np.where(rows % 3 == 0, L.ROPE_TWIST, 1.0).astype(F32)
            left = rows >= cy - start
            strand = rows <= cy - start
            right = rows > cy - start
            rows = np.concatenate([rows[strand], rows[left], rows[right]])
            cols = np.concatenate([cols[strand], cols[left] - 1, cols[right] + 1])
            legs = np.ones(int(left.sum()), F32), np.full(int(right.sum()), far_leg, F32)
            shade = np.concatenate([shade[strand], *legs])[:, None]
            img[rows, cols] += (L.ROPE * shade - img[rows, cols]) * L.ROPE_HIDES
        seat = (np.abs(x - cx) <= half + 0.01) & (y >= cy) & (y < cy + 3)
        face = np.select([y == cy, y == cy + 1], [0, 1], 2)
        snow = keyed(t, L.SNOW)
        planks = np.stack(L.PLANK) + (np.stack(L.PLANK_FROST) - np.stack(L.PLANK)) * snow
        img = np.where(seat[..., None], planks[face], img)
        top, bottom, start, fade, end = L.SEAT_SHADOW
        across = np.clip(x - (cx + start), 0.0, 1.0)
        across = across * np.clip((cx + end - x) / (end - fade), 0.0, 1.0)
        shadow = across * ((y >= top) & (y <= bottom) & self.land)
        cover = self.grass.snow_cover(t)
        snowy = 0.0 if cover is None else cover[..., None]
        dim = L.SEAT_DIM[0] + (L.SEAT_DIM[1] - L.SEAT_DIM[0]) * snowy
        img = img * (1.0 - (1.0 - dim) * shadow[..., None])
        if snow > 0:
            cap = ((np.abs(x - cx) <= half - 0.5) & (y == cy - 1)).astype(F32)
            img = img + (L.SEAT_SNOW - img) * (cap * snow)[..., None]
        return img


# the seasons and their turns; the swing's peaks (1.05, 3.15) and rests (0, 2.1); the thaw, from
# the first melt to the last flower; the loop's end
TIMES = [
    0.0, 0.4, 1.05, 2.1, 3.15, 4.5, 5.25, 6.2, 7.35, 8.4, 9.0, 9.45, 10.5, 11.55, 12.0, 12.65,
    13.2, 13.65, 14.2, 15.0, 15.4, 16.8, 17.85, 18.9, 19.4, 19.7, 19.95, 20.3, 20.6, 20.99,
    21.45, 22.2, 22.85, 23.5, 24.15, 24.8, 25.45, 26.1, 26.75, 27.4, 27.99,
]  # fmt: skip


@pytest.fixture(scope="module")
def dense():
    return DenseLakeside(seed=7)


def in_season(t: float, *scenes: Lakeside) -> None:
    """Weigh the scenes' seasons as ``draw`` does at ``t``, without drawing."""
    cold = keyed(t, L.COLD)
    autumn = keyed(t, L.TURN) * (1.0 - cold)
    for scene in scenes:
        scene.weights = np.array([1.0 - autumn - cold, autumn, cold], F32)


def noise(t: float) -> np.ndarray:
    """A canvas of random colours, so that every dot differs and a stray write shows."""
    return np.random.default_rng(int(t * 100)).random((H, W, 3), dtype=F32)


@pytest.mark.parametrize("t", TIMES)
def test_whole_frames_match_the_dense_scene(lakeside, dense, t):
    assert np.array_equal(lakeside.draw(t), dense.draw(t))


@pytest.mark.parametrize("t", TIMES[::2])
def test_meadow_matches_the_dense_meadow(lakeside, dense, t):
    img, before = noise(t), noise(t)

    out = lakeside.meadow(img, t)

    assert np.array_equal(out, dense.meadow(img, t))
    assert np.array_equal(img, before)  # the canvas it was given is left alone


@pytest.mark.parametrize("t", TIMES[::2])
def test_tree_matches_the_dense_tree(lakeside, dense, t):
    in_season(t, lakeside, dense)
    img, before = noise(t), noise(t)

    out = lakeside.tree(img, t)

    assert np.array_equal(out, dense.tree(img, t))
    assert np.array_equal(img, before)


@pytest.mark.parametrize("t", TIMES[::2])
def test_wood_in_front_of_the_leaves_matches_the_dense_wood(lakeside, dense, t):
    in_season(t, lakeside, dense)
    img, before = noise(t), noise(t)

    out = lakeside.wood_over_leaves(img)

    assert np.array_equal(out, dense.wood_over_leaves(img))
    assert np.array_equal(img, before)


@pytest.mark.parametrize("foliage", [0.0, 0.35, 0.8, 0.97, 1.0])
@pytest.mark.parametrize("t", TIMES[1::3])
def test_limbs_through_the_leaves_match_the_dense_limbs(lakeside, dense, t, foliage):
    # Arrange: leaves on about half the dots, as the crown thins
    in_season(t, lakeside, dense)
    img, before = noise(t), noise(t)
    leafy = np.random.default_rng(int(t * 100) + 1).random((H, W)) < 0.5

    # Act
    out = lakeside.limbs_through_leaves(img, t, foliage, leafy)

    # Assert
    assert np.array_equal(out, dense.limbs_through_leaves(img, t, foliage, leafy))
    assert np.array_equal(img, before)


@pytest.mark.parametrize("t", TIMES[::2])
def test_swing_matches_the_dense_swing(lakeside, dense, t):
    in_season(t, lakeside, dense)
    img, before = noise(t), noise(t)

    out = lakeside.swing(img, t)

    assert np.array_equal(out, dense.swing(img, t))
    assert np.array_equal(img, before)
