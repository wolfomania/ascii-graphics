import numpy as np
import pytest

from dotscape.scenes.lakeside import Lakeside
from dotscape.scenes.lakeside_colour import ramp
from dotscape.scenes.lakeside_grass import (
    CAPTION,
    GRASS_FADE,
    SNOW_FROM,
    SNOW_STEP,
    SNOWFIELD,
    THIN,
    TOP,
    WINTER_LIGHT,
)
from dotscape.scenes.lakeside_grass_maps import (
    BANK_GRASS,
    BANK_TOP,
    GRASS_BARE,
    GRASS_SUMMER,
    GRASS_TURNS,
    GRASS_WINTER,
)
from dotscape.scenes.lakeside_maps import letters
from dotscape.scenes.lakeside_snow_maps import SNOW_LIGHT, SNOW_SETTLES, SNOW_THAWS
from dotscape.scenes.lakeside_spring_ground import MELT, thaw_fields
from dotscape.scenes.lakeside_time import LOOP

LIGHTS = (GRASS_SUMMER, GRASS_BARE, GRASS_WINTER, SNOW_LIGHT)
TIMES = (GRASS_TURNS, SNOW_SETTLES, SNOW_THAWS)
GRASS_MAPS = (GRASS_SUMMER, GRASS_BARE, GRASS_WINTER, GRASS_TURNS)  # from the bank down
SNOW_MAPS = (SNOW_LIGHT, SNOW_SETTLES, SNOW_THAWS)  # from the meadow's top down


@pytest.fixture(scope="module")
def scene():
    return Lakeside()


@pytest.fixture(scope="module")
def grass(scene):
    return scene.grass


def bank_marks():
    return np.array([[mark == "#" for mark in row] for row in BANK_GRASS])


def light_at(grass, t, keep):
    keep = np.full(grass.x.shape, keep, np.float32)
    return grass.light(t, keep, 1.0 - (1.0 - grass.sunlit) * keep)


@pytest.mark.parametrize("rows", GRASS_MAPS)
def test_each_grass_map_covers_the_bank_and_the_meadow_dot_by_dot(rows):
    assert letters(rows).shape == (162 - BANK_TOP, 135)


@pytest.mark.parametrize("rows", SNOW_MAPS)
def test_each_snow_map_covers_the_meadow_from_row_122_down_dot_by_dot(rows):
    assert letters(rows).shape == (162 - TOP, 135)


@pytest.mark.parametrize("rows", LIGHTS)
def test_the_grass_light_maps_hold_lights_from_0_to_35(rows):
    table = letters(rows)
    assert table.min() >= 0
    assert table.max() <= 35


@pytest.mark.parametrize("rows", GRASS_MAPS)
def test_the_grass_maps_hold_nothing_under_the_caption_the_trunk_or_the_lake(grass, rows):
    hidden = ~grass.lit[BANK_TOP:]
    assert (letters(rows)[hidden] == 0).all()


@pytest.mark.parametrize("rows", SNOW_MAPS)
def test_the_snow_maps_hold_nothing_under_the_caption_or_the_trunk(grass, rows):
    hidden = ~grass.measured[TOP:]
    assert (letters(rows)[hidden] == 0).all()


def test_the_bank_grass_takes_its_measured_light_as_the_meadow_does(grass):
    bank = grass.ground & (grass.y < TOP)
    assert (grass.lit[bank]).all()
    assert (grass.summer[bank] > 0).mean() > 0.9  # its light was measured, dot by dot
    light = light_at(grass, 2.0, keep=1.0)
    assert np.allclose(light[bank], grass.summer[bank])


def test_the_bank_map_covers_each_dot_of_the_rows_from_its_top_down_to_the_meadow():
    assert len(BANK_GRASS) == TOP - BANK_TOP
    assert {len(row) for row in BANK_GRASS} == {135}
    assert set("".join(BANK_GRASS)) == {"#", "."}


def test_the_near_bank_is_grass_on_the_measured_dots_and_lake_on_the_others(scene):
    rows = slice(BANK_TOP, TOP)
    open_ = ~scene.trunk[rows]
    assert np.array_equal(scene.grass.ground[rows], bank_marks() & open_)
    assert np.array_equal(scene.water[rows], ~bank_marks() & open_)
    assert not scene.grass.ground[:BANK_TOP].any()  # no blade of grass stands higher


def test_in_summer_the_bank_shows_grass_on_its_dots_and_the_lake_between_them(scene):
    img = scene.draw(2.0) * 255
    rows = slice(BANK_TOP + 1, TOP)  # the swing's seat passes over the top row
    marks, shown = bank_marks()[1:], img[rows]
    inside = (np.arange(135) < 112)[None, :]
    grass_dots, lake_dots = marks & inside, ~marks & inside
    teal = shown[..., 2] > shown[..., 0] + 10  # the lake: blue over red; grass, lit or shaded, not
    assert teal[grass_dots].mean() < 0.05
    assert teal[lake_dots].mean() > 0.9


def test_the_measured_grass_stops_at_the_caption(grass):
    top, left = CAPTION
    assert not grass.measured[top:, : left + 1].any()
    assert grass.measured[TOP:top].any()


def test_every_dot_of_grass_turns_while_the_leaves_fall(grass):
    turns = grass.turns[grass.lit]
    assert turns.min() >= 8.0
    assert turns.max() <= 13.6


@pytest.mark.parametrize("t", [0.5, 3.5, 6.5])
def test_before_the_leaves_fall_the_grass_has_its_summer_light(grass, t):
    light = light_at(grass, t, keep=1.0)
    assert np.allclose(light[grass.measured], grass.summer[grass.measured])


def test_a_dot_of_grass_keeps_its_summer_light_until_its_moment_to_turn(grass):
    t = 10.0
    light = light_at(grass, t, keep=1.0)
    waiting = grass.measured & (grass.turns > t + GRASS_FADE / 2)
    assert waiting.sum() > 100
    assert np.allclose(light[waiting], grass.summer[waiting])


def test_a_dot_of_grass_takes_its_bare_light_once_it_has_turned(grass):
    t = WINTER_LIGHT[0] - 0.1
    light = light_at(grass, t, keep=0.0)
    turned = grass.measured & (grass.turns < t - GRASS_FADE / 2)
    assert turned.sum() > 1000
    assert np.allclose(light[turned], grass.bare[turned])


def test_a_dot_of_grass_fades_to_its_bare_light_over_a_second_half_way_at_its_moment(grass):
    # the shade leaves each patch of grass over about a second, not at once
    assert 0.5 <= GRASS_FADE <= 2.0
    change = grass.measured & (np.abs(grass.bare - grass.summer) > 0.1)
    some = change & (grass.turns > 9.0) & (grass.turns < 11.0)
    assert some.sum() > 100
    y, x = np.nonzero(some)
    for i in range(0, len(y), max(1, len(y) // 40)):
        dot = (y[i], x[i])
        moment = float(grass.turns[dot])
        summer, bare = grass.summer[dot], grass.bare[dot]
        for lead, share in ((-GRASS_FADE / 4, 0.25), (0.0, 0.5), (GRASS_FADE / 4, 0.75)):
            light = light_at(grass, moment + lead, keep=1.0)[dot]
            assert light == pytest.approx(summer + (bare - summer) * share, abs=1e-5)


def test_the_grass_takes_winters_grey_light_before_the_snow(grass):
    t = WINTER_LIGHT[1] + 0.05
    light = light_at(grass, t, keep=0.0)
    turned = grass.measured & (grass.turns < t - GRASS_FADE / 2)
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


def test_each_measured_dot_whitens_at_its_own_measured_time_and_melts_at_its_own_second(grass):
    m = grass.measured
    settle, _ = SNOW_FROM
    assert np.allclose(grass.settles[m], settle + grass.rows(SNOW_SETTLES)[m] * SNOW_STEP)
    # the thaw is no longer measured: its ragged front, from the water's edge, is a field of its own
    assert np.array_equal(grass.melts, thaw_fields(grass)[0])
    assert len(np.unique(grass.melts[m])) > m.sum() // 2  # each at a second of its own


def test_the_snow_comes_between_13_and_15_and_a_half_seconds_and_goes_before_the_year_ends(grass):
    m = grass.measured
    assert 13.3 <= grass.settles[m].min() <= grass.settles[m].max() <= 15.3
    assert MELT[0] - 1e-3 <= grass.melts[m].min() <= grass.melts[m].max() <= MELT[1] + 1e-3
    assert grass.melts[m].max() + THIN < LOOP  # the last dot is bare before the year turns...
    assert (grass.snow_cover(LOOP - 0.05) == 0.0).all()  # ...and so is the whole meadow


def test_a_dot_is_bare_just_before_its_snow_and_white_just_after(grass):
    m = grass.measured
    for t in (13.8, 14.2, 14.6):
        cover = grass.snow_cover(t)
        assert (cover[m & (grass.settles > t + 0.35)] < 0.01).all()
        assert (cover[m & (grass.settles < t - 0.15)] > 0.99).all()


def test_a_dot_keeps_its_snow_until_just_before_it_melts(grass):
    # the melt thins the cover over THIN seconds, half way at the dot's own second
    m = grass.measured
    for t in (22.0, 22.7, 23.4):
        cover = grass.snow_cover(t)
        waiting, gone = m & (grass.melts > t + 0.31 * THIN), m & (grass.melts < t - 0.65 * THIN)
        assert waiting.any() and gone.any()  # some dots are still to melt and some are bare
        assert (cover[waiting] > 0.99).all()
        assert (cover[gone] < 0.01).all()


def test_the_snow_lies_as_white_as_measured(grass):
    m = grass.measured
    level = grass.rows(SNOW_LIGHT)[m] / 35
    assert np.allclose(grass.snowfield[m], ramp(SNOWFIELD, level))


def test_open_snow_is_brighter_than_white_until_the_dots_texture_dims_it():
    assert max(SNOWFIELD[-1]) > 255


def test_the_tufts_on_the_bank_stand_white_with_snow_in_deep_winter():
    # Arrange
    scene = Lakeside()
    grass = scene.grass
    y, x = np.mgrid[0 : grass.land.shape[0], 0 : grass.land.shape[1]]
    tufts = grass.ground & ~grass.land & (y >= 110) & (x < 112)

    # Act
    colour = scene.draw(16.0)[tufts].mean(axis=0) * 255

    # Assert: the target is about (207, 215, 226)
    assert colour @ np.array([0.299, 0.587, 0.114]) > 195
    assert colour[2] > colour[0] + 10  # snow in the water's shadow is a little blue
