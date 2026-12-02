import numpy as np
import pytest

from dotscape.scenes.lakeside import Lakeside
from dotscape.scenes.lakeside_grass import CAPTION, TOP, WINTER_LIGHT
from dotscape.scenes.lakeside_grass_maps import (
    GRASS_BARE,
    GRASS_SUMMER,
    GRASS_TURNS,
    GRASS_WINTER,
)
from dotscape.scenes.lakeside_maps import letters
from dotscape.scenes.lakeside_time import TICK

LIGHTS = (GRASS_SUMMER, GRASS_BARE, GRASS_WINTER)


@pytest.fixture(scope="module")
def grass():
    return Lakeside().grass


def light_at(grass, t, keep):
    keep = np.full(grass.x.shape, keep, np.float32)
    return grass.light(t, keep, 1.0 - (1.0 - grass.sunlit) * keep)


@pytest.mark.parametrize("rows", [*LIGHTS, GRASS_TURNS])
def test_each_grass_map_covers_the_meadow_from_row_122_down_dot_by_dot(rows):
    assert letters(rows).shape == (162 - TOP, 135)


@pytest.mark.parametrize("rows", LIGHTS)
def test_the_grass_light_maps_hold_lights_from_0_to_35(rows):
    table = letters(rows)
    assert table.min() >= 0
    assert table.max() <= 35


@pytest.mark.parametrize("rows", [*LIGHTS, GRASS_TURNS])
def test_the_maps_hold_nothing_under_the_caption_or_the_trunk(grass, rows):
    hidden = ~grass.measured[TOP:]
    assert (letters(rows)[hidden] == 0).all()


def test_the_measured_grass_stops_at_the_caption(grass):
    top, left = CAPTION
    assert not grass.measured[top:, : left + 1].any()
    assert grass.measured[TOP:top].any()


def test_every_dot_of_grass_turns_while_the_leaves_fall(grass):
    turns = grass.turns[grass.measured]
    assert turns.min() >= 8.0
    assert turns.max() <= 13.6


@pytest.mark.parametrize("t", [0.5, 3.5, 6.5])
def test_before_the_leaves_fall_the_grass_has_its_summer_light(grass, t):
    light = light_at(grass, t, keep=1.0)
    assert np.allclose(light[grass.measured], grass.summer[grass.measured])


def test_a_dot_of_grass_keeps_its_summer_light_until_its_moment_to_turn(grass):
    t = 10.0
    light = light_at(grass, t, keep=1.0)
    waiting = grass.measured & (grass.turns > t + TICK)
    assert waiting.sum() > 100
    assert np.allclose(light[waiting], grass.summer[waiting])


def test_a_dot_of_grass_takes_its_bare_light_once_it_has_turned(grass):
    t = WINTER_LIGHT[0] - 0.1
    light = light_at(grass, t, keep=0.0)
    turned = grass.measured & (grass.turns < t - TICK)
    assert turned.sum() > 1000
    assert np.allclose(light[turned], grass.bare[turned])


def test_the_grass_takes_winters_grey_light_before_the_snow(grass):
    t = WINTER_LIGHT[1] + 0.05
    light = light_at(grass, t, keep=0.0)
    turned = grass.measured & (grass.turns < t - TICK)
    assert np.allclose(light[turned], grass.winter[turned], atol=1e-6)


def test_in_spring_the_sunlit_grass_has_its_summer_light_again(grass):
    light = light_at(grass, 19.5, keep=0.0)
    sunny = grass.measured & (grass.sunlit == 1.0)
    assert sunny.sum() > 100
    assert np.allclose(light[sunny], grass.summer[sunny])


def test_in_spring_the_shade_comes_back_where_it_was(grass):
    shaded = grass.measured & (grass.sunlit == 0.0)
    assert shaded.sum() > 100
    gone = light_at(grass, 19.5, keep=0.0)
    back = light_at(grass, 20.9, keep=1.0)
    assert np.allclose(gone[shaded], grass.winter[shaded])
    assert np.allclose(back[shaded], grass.summer[shaded])
