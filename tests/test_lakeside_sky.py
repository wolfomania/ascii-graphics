"""Lakeside's far side: the year's mix, the sky's colours, the tree line, the winter snow and the
season pictures."""

import numpy as np
import pytest

from dotscape.scenes import lakeside_sky as sky
from dotscape.scenes.lakeside import LOOP, WATER, Lakeside
from dotscape.scenes.lakeside_spring_score import warp

ROWS, WIDTH = 86, 135


@pytest.fixture(scope="module")
def far():
    return sky.FarSide(ROWS, WIDTH)


def luminance(img):
    return img @ np.array([0.299, 0.587, 0.114], np.float32)


# ---- the year ---------------------------------------------------------------------
def test_the_loop_matches_the_scene_and_the_water_starts_where_the_far_side_ends():
    assert sky.LOOP == LOOP
    assert WATER == ROWS


@pytest.mark.parametrize("t", np.arange(0.0, LOOP, 0.37))
def test_season_mix_is_a_float32_set_of_shares_that_adds_up_to_one(t):
    mix = sky.season_mix(t)
    assert mix.dtype == np.float32 and mix.shape == (3,)
    assert mix.min() >= -1e-6
    assert mix.sum() == pytest.approx(1.0, abs=1e-6)


def test_season_mix_repeats_every_year():
    for t in (0.3, 6.1, 13.0, 19.9, 20.7, 23.4, 27.8):
        assert np.allclose(sky.season_mix(t), sky.season_mix(t + LOOP))


@pytest.mark.parametrize(
    ("t", "season"),
    [(0.5, sky.SUMMER), (3.3, sky.SUMMER), (8.5, sky.AUTUMN), (10.5, sky.AUTUMN),
     (16.0, sky.WINTER), (17.5, sky.WINTER), (19.0, sky.WINTER)],
)  # fmt: skip
def test_season_mix_is_one_season_alone_between_the_changes(t, season):
    assert sky.season_mix(t)[season] == pytest.approx(1.0, abs=1e-6)


def test_winter_comes_in_slower_than_the_water_turns_grey():
    # the sky is still mostly autumn a second after the water has gone grey
    assert 0.2 < sky.season_mix(12.7)[sky.WINTER] < 0.35
    assert sky.season_mix(13.6)[sky.WINTER] < 0.9
    assert sky.season_mix(15.0)[sky.WINTER] == pytest.approx(1.0)


def test_spring_thaw_hands_winter_back_to_summer_without_autumn():
    # the sky's thaw, stretched over the spring: the old 19.2 s to the loop's end
    for t in np.arange(warp("sky", 19.2), LOOP, 0.1):
        assert sky.season_mix(t)[sky.AUTUMN] == pytest.approx(0.0, abs=1e-6)
    assert sky.season_mix(warp("sky", 20.4))[sky.SUMMER] == pytest.approx(0.74, abs=0.01)


# ---- the tree line ------------------------------------------------------------------
def test_tree_tops_are_whole_rows_inside_the_tree_line_band():
    tops = sky.tree_tops(WIDTH)
    assert tops.dtype == np.float32 and tops.shape == (WIDTH,)
    assert np.array_equal(tops, np.round(tops))
    assert tops.min() >= 66 and tops.max() <= 76


def test_tree_tops_follow_the_measured_digits_and_repeat_past_them():
    tops = sky.tree_tops(WIDTH)
    measured = len(sky.TOPS)
    assert tops[0] == 60 + int(sky.TOPS[0], 16)
    assert np.array_equal(tops[:measured], [60 + int(c, 16) for c in sky.TOPS])
    assert np.array_equal(tops[measured : measured + 14], tops[measured - 14 : measured])


def test_tree_tops_can_be_asked_for_fewer_columns_than_measured():
    assert sky.tree_tops(20).shape == (20,)


def test_every_far_tree_dot_lies_at_or_below_its_top(far):
    y = np.arange(ROWS)[:, None]
    assert np.array_equal(far.trees, y >= far.tops[None, :])
    assert far.trees[:60].sum() == 0


# ---- snow caught in the trees --------------------------------------------------------
def test_speck_mask_covers_a_tenth_of_the_trees_between_their_tops_and_the_mist(far):
    specks = sky.speck_mask(ROWS, WIDTH)
    rows = slice(sky.SPECK_ROW, sky.SPECK_ROW + len(sky.SPECKS))
    share = specks[rows, :114].sum() / far.trees[rows, :114].sum()
    assert 0.08 < share < 0.14


def test_speck_mask_stays_inside_the_measured_window():
    specks = sky.speck_mask(ROWS, WIDTH)
    assert not specks[: sky.SPECK_ROW].any()
    assert not specks[sky.SPECK_ROW + len(sky.SPECKS) :].any()
    assert not specks[:, 114:].any()


@pytest.mark.parametrize(
    ("word", "column"), [("2" + "0" * 28, 0), ("1" + "0" * 28, 1), ("0" * 28 + "1", 113)]
)
def test_speck_mask_reads_bit_113_minus_x_for_column_x(monkeypatch, word, column):
    monkeypatch.setattr(sky, "SPECKS", (word,) + sky.SPECKS[1:])
    assert np.nonzero(sky.speck_mask(ROWS, WIDTH)[sky.SPECK_ROW])[0].tolist() == [column]


def test_speck_mask_fits_a_canvas_that_ends_before_the_window():
    assert sky.speck_mask(40, 135).shape == (40, 135)
    assert not sky.speck_mask(40, 135).any()


def test_specks_are_light_snow_in_winter_and_absent_in_the_other_seasons(far):
    specks = sky.speck_mask(ROWS, WIDTH) & far.trees
    row = sky.SPECK_ROW + 5
    cols = np.nonzero(specks[row])[0]
    plain = far.trees[row] & ~specks[row]
    lit = luminance(far.shore[sky.WINTER])[row]
    assert (lit[cols] - np.median(lit[plain])).min() > 0.1
    for season in (sky.SUMMER, sky.AUTUMN):
        lum = luminance(far.shore[season])[row]
        assert np.abs(np.diff(lum[10:100])).max() < 0.05


# ---- the season pictures --------------------------------------------------------------
def test_pictures_are_float32_unit_range_season_stacks(far):
    for stack in (far.hills, far.shore):
        assert stack.dtype == np.float32 and stack.shape == (3, ROWS, WIDTH, 3)
        assert stack.min() >= 0.0 and stack.max() <= 1.0


# one moment in each season, when the sky holds its season's colours
SEASON_AT = {sky.SUMMER: 2.0, sky.AUTUMN: 7.5, sky.WINTER: 17.0}


def picture(far, season):
    """The sky and hills at a moment of ``season`` alone."""
    mix = np.zeros(3, np.float32)
    mix[season] = 1.0
    return far.sky_and_hills(SEASON_AT[season], mix)


@pytest.mark.parametrize("t", np.arange(0.0, LOOP, 0.37))
def test_the_sky_colours_are_float32_and_repeat_every_year(t):
    colours = sky.sky_colours(t)
    assert colours.dtype == np.float32 and colours.shape == (4, 3)
    assert np.isfinite(colours).all()
    assert np.allclose(colours, sky.sky_colours(t + LOOP), atol=1e-6)


def test_the_sky_colours_pass_through_each_keyframe():
    for second, *colours in sky.SKY:
        assert np.allclose(sky.sky_colours(second) * 255, colours, atol=1e-3)


def test_the_sky_is_warm_around_the_sun_in_early_autumn_and_cool_at_the_crowns_edge(far):
    autumn = far.sky(7.5, sky.season_mix(7.5)) * 255
    hx, hy, _ = sky.HALO
    centre, edge = autumn[int(hy), int(hx)], autumn[28, 3]
    assert centre[0] > centre[2] + 40  # red over blue around the sun
    assert edge[2] > centre[2] + 15 and edge[1] > edge[0]  # mint at the edge of the crown


@pytest.mark.parametrize("t", [10.0, 10.5, 11.0, 11.5])
def test_the_sky_at_the_crowns_big_hole_holds_its_colour_while_the_leaves_come_down(far, t):
    # the big hole at the crown's left edge keeps the same mint sky from 9 s until
    # the last leaves are down: any warmth seen through the crown then is the leaves', not the
    # sky's
    def hole(second):
        return (far.sky(second, sky.season_mix(second)) * 255)[23:30, 0:8].reshape(-1, 3).mean(0)

    red, green, _ = hole(t)
    assert np.abs(hole(t) - hole(9.0)).max() < 8
    assert green > red


def test_the_sky_turns_grey_as_spring_comes():
    _, far_off, _, _ = sky.sky_colours(warp("sky", 20.0)) * 255
    assert np.ptp(far_off) < 10  # a grey with no tint
    summer = sky.sky_colours(2.0) * 255
    assert far_off[1] < summer[1][1] - 10  # far less green than the summer sky


@pytest.mark.parametrize("t", np.arange(0.0, LOOP, 0.5))
def test_the_sky_and_hills_stay_in_range_all_year(far, t):
    out = far.sky_and_hills(t, sky.season_mix(t))
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_the_hills_blend_linearly_between_seasons_under_one_sky(far):
    mix = np.array([0.5, 0.0, 0.5], np.float32)
    out = far.sky_and_hills(17.0, mix)
    hills = (far.hills[sky.SUMMER] + far.hills[sky.WINTER]) / 2
    expected = far.sky(17.0, mix) * (1.0 - far.cover) + hills * far.cover
    assert np.allclose(out, np.clip(expected, 0.0, 1.0), atol=1e-6)
    assert out.dtype == np.float32


def test_the_sky_is_the_same_whatever_the_hills_season_away_from_the_sun(far):
    one, other = (np.array(m, np.float32) for m in ((1, 0, 0), (0, 0, 1)))
    away = far.spot[..., 0] < 1e-3
    assert np.allclose(far.sky(9.0, one)[away], far.sky(9.0, other)[away], atol=1e-3)


def test_winter_sky_and_hills_are_paler_than_summers_and_autumns(far):
    mean = [luminance(picture(far, s))[:60].mean() for s in range(3)]
    assert mean[sky.WINTER] > mean[sky.SUMMER] + 0.1
    assert mean[sky.WINTER] > mean[sky.AUTUMN] + 0.1


def test_the_winter_sky_darkens_towards_the_top_edge(far):
    lum = luminance(picture(far, sky.WINTER))
    assert lum[0, 100] < lum[9, 100]


def test_the_sky_is_brightest_where_the_glow_is_in_every_season(far):
    for season in range(3):
        lum = luminance(picture(far, season))
        assert lum[28, 25] > lum[28, 125]


def test_the_ridge_is_a_step_from_sky_to_hill_in_the_summer_picture(far):
    ridge = sky.along(sky.RIDGE, np.arange(WIDTH, dtype=np.float32))
    lum = luminance(picture(far, sky.SUMMER))
    for x in (60, 70, 85):
        row = int(ridge[x])
        assert lum[row - 1, x] - lum[row, x] > 0.15  # sky just above, hill just below


def test_hills_grow_darker_down_the_rows_in_summer_and_autumn(far):
    for season in (sky.SUMMER, sky.AUTUMN):
        lum = luminance(far.hills[season])
        assert lum[40:46, 80:110].mean() > lum[60:66, 80:110].mean()


def test_the_far_shore_is_darker_than_the_hill_behind_it_until_the_haze(far):
    for season in range(3):
        trees = luminance(far.shore[season])[72:76, 90:113].mean()
        hill = luminance(far.hills[season])[56:62, 90:113].mean()
        assert trees < hill


def test_haze_lightens_towards_the_mist_line_in_every_season(far):
    for season in range(3):
        lum = luminance(far.shore[season])[:, 80:110].mean(axis=1)
        assert lum[84] > lum[80] > lum[76]


def test_the_far_shore_darkens_to_the_right_in_summer_and_autumn(far):
    for season in (sky.SUMMER, sky.AUTUMN):
        lum = luminance(far.shore[season])
        assert lum[72:78, 12:24].mean() > lum[72:78, 100:112].mean()


# ---- painting -------------------------------------------------------------------------
def test_paint_shore_replaces_only_the_tree_dots_and_returns_the_same_canvas(far):
    img = np.full((162, WIDTH, 3), 0.5, np.float32)
    mix = np.array([1.0, 0.0, 0.0], np.float32)
    out = far.paint_shore(img, mix)
    assert out is img
    assert np.allclose(img[:ROWS][~far.trees], 0.5)
    assert np.allclose(img[:ROWS][far.trees], far.shore[sky.SUMMER][far.trees])
    assert np.allclose(img[ROWS:], 0.5)


@pytest.mark.parametrize("t", [17.0, 23.0])  # in winter, and while the thaw spreads
def test_paint_shore_keeps_float32(t):
    far = sky.FarSide(ROWS, WIDTH)
    mix = sky.season_mix(t)
    far.sky_and_hills(t, mix)  # the sky is painted first, and tells the shore the moment
    img = np.zeros((ROWS, WIDTH, 3), np.float32)
    assert far.paint_shore(img, mix).dtype == np.float32


# ---- inside the scene -------------------------------------------------------------------
def test_scene_far_side_matches_its_helpers(lakeside):
    assert isinstance(lakeside.far, sky.FarSide)
    assert np.array_equal(lakeside.tops, lakeside.far.tops)


@pytest.mark.parametrize("t", [0.5, 6.0, 13.0, 17.0, 20.0, 23.0, 27.5])
def test_scene_backdrop_is_the_season_mix_of_the_pictures(lakeside, t):
    img = lakeside.backdrop(t)
    assert img.shape == (162, WIDTH, 3) and img.dtype == np.float32
    assert np.allclose(img[:ROWS], lakeside.far.sky_and_hills(t, sky.season_mix(t)), atol=1e-6)


def test_scene_far_shore_does_not_touch_the_water_rows():
    scene = Lakeside(seed=7)
    img = scene.backdrop(17.0)
    below = img[WATER:].copy()
    scene.far_shore(img)
    assert np.array_equal(img[WATER:], below)


def test_the_backdrop_does_not_depend_on_the_seed():
    a, b = Lakeside(seed=1), Lakeside(seed=99)
    assert np.array_equal(a.backdrop(9.0), b.backdrop(9.0))
