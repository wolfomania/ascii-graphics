"""Spring's flowers grow only on the ground, whatever the seed."""

import numpy as np
import pytest

from dotscape.scenes import get_scene
from dotscape.scenes import lakeside_spring_life as life

F32 = np.float32


def lone_flower(col: int, row: int):
    """The arguments of ``clump`` for one flower at (``col``, ``row``)."""
    x, y = np.array([float(col)], F32), np.array([float(row)], F32)
    timing = (np.array([[1.0, 0.5, 0.2]], F32), np.array([24.0], F32), np.array([27.0], F32))
    return x, y, np.array([row]), np.array([col]), timing


def dots_of(flower: dict) -> set[tuple[int, int]]:
    return {(int(x), int(y)) for x, y in zip(flower["x"], flower["y"], strict=True)}


@pytest.mark.parametrize("seed", range(1, 13))
def test_every_dot_of_every_clump_is_on_the_land_and_off_the_trunk(seed):
    scene = get_scene("lakeside", seed)
    flowers = scene.spring.flowers
    col, row = np.floor(flowers["x"]).astype(int), np.floor(flowers["y"]).astype(int)
    height, width = scene.land.shape
    assert ((col >= 0) & (col < width) & (row >= 0) & (row < height)).all()
    assert scene.land[row, col].all()
    assert not scene.trunk[row, col].any()


@pytest.mark.parametrize("seed", range(40))
def test_a_clump_adds_no_dot_where_there_is_no_ground(seed):
    ground = np.zeros((8, 8), bool)
    ground[3, 3] = ground[3, 4] = ground[4, 3] = True  # the flower, the dot on its right, below it
    x, y, rows, cols, timing = lone_flower(3, 3)
    flower = life.clump(x, y, rows, cols, timing, seed, ground)
    assert dots_of(flower) <= {(3, 3), (4, 3), (3, 4)}


@pytest.mark.parametrize("seed", range(40))
def test_a_clump_at_the_edge_of_the_picture_stays_inside_it(seed):
    ground = np.ones((5, 5), bool)
    for col, row in ((0, 0), (4, 4), (0, 4)):
        x, y, rows, cols, timing = lone_flower(col, row)
        flower = life.clump(x, y, rows, cols, timing, seed, ground)
        assert all(0 <= px < 5 and 0 <= py < 5 for px, py in dots_of(flower))


def test_the_dots_of_a_clump_keep_their_own_seconds_and_a_dot_a_little_later_each():
    ground = np.ones((9, 9), bool)
    for seed in range(40):
        x, y, rows, cols, timing = lone_flower(4, 4)
        flower = life.clump(x, y, rows, cols, timing, seed, ground)
        assert (
            len(flower["x"]) == len(flower["opens"]) == len(flower["nod"]) == len(flower["colour"])
        )
        assert flower["opens"][0] == 24.0 and (flower["opens"][1:] > 24.0).all()
        assert (flower["closes"] == 27.0).all()
        assert (flower["colour"][1:] < flower["colour"][0]).all()  # the added dots are a bit darker


def test_planting_on_ground_with_no_room_gives_no_flowers_and_blooms_nothing():
    none = np.zeros((20, 20), bool)
    grid = np.zeros((20, 20), F32)
    flowers = life.plant(none, grid, grid, grid, 7, ~none)
    assert len(flowers["x"]) == 0 and flowers["colour"].shape == (0, 3)
    assert life.bloom(np.zeros((20, 20, 3), F32), flowers, 25.0, 0.0) == 0
