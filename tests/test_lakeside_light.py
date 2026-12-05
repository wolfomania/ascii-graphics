"""The light on the lake: shafts of sun, the sun's glare, sparkles and the colours of the water."""

import numpy as np
import pytest

from dotscape.scenes.lakeside import LOOP, H, W
from dotscape.scenes.lakeside_light import (
    GLARE_LEVEL,
    GLARES,
    SHAFT_COLD,
    SHAFT_FADE,
    SHAFT_ROW,
    SHAFT_TURN,
    SHIMMER_STEP,
    SLOT,
    SPARKLE_CAP,
    STREAK_STEP,
    WATER,
    WATER_COLD,
    WATER_ROWS,
    WATER_TURN,
    YEAR,
    by_row,
    drift,
    flicker,
    glare_field,
    season_mix,
    shaft_cover,
    slot_of,
    sparkle_odds,
    sparkles,
    track,
)

Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
SUMMER = np.array([1, 0, 0], np.float32)
AUTUMN = np.array([0, 1, 0], np.float32)
WINTER = np.array([0, 0, 1], np.float32)
LOOPING = ((2.0, 0.0), (4.0, 1.0), (30.0, 0.0))  # up to 1 at 4 s, back to 0 a year after the start
TRACKS = ((WATER_TURN, WATER_COLD), (SHAFT_TURN, SHAFT_COLD))
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
ONE_BAND = ((10.0, 0.0, 20.0, 0.0, 0.0, 1.0),)  # columns 10 to 20, straight down, full strength
ACROSS = np.arange(0.0, 30.0, dtype=np.float32)
CORE = (40.0, 100.0, 10.0, 4.0, 1.0)
HALO = (42.0, 104.0, 20.0, 15.0, 0.5)
NOTHING = (0.0, 0.0, 1.0, 1.0, 0.0)
# five moments well inside each season, where the lake's colours have settled
SETTLED = ((0.5, 1.5, 2.5, 3.5, 4.5), (8.5, 9.5, 10.5, 11.5, 12.2), (14.5, 15.5, 16.5, 17.5, 18.5))


def cover_across(shafts, row=SHAFT_ROW):
    """Cover of bands along one row of dots, columns 0 to 29."""
    return shaft_cover(ACROSS, np.full_like(ACROSS, row), shafts)


def lit_lake(scene, t):
    """The lake alone on a black canvas: water, shafts, glare and sparkles at time ``t``."""
    return scene.lake(np.zeros((H, W, 3), np.float32), t)


def luminance(img):
    return img @ LUMA


def share_in_glare(picks, xs, ys):
    """Share of the picked dots that lie in the lower-left glare."""
    return float(((np.abs(xs[picks] - 45) < 15) & (np.abs(ys[picks] - 106) < 8)).mean())


# ---- looping tracks and the seasons they mix --------------------------------------
def test_track_hits_its_keys_and_joins_them_with_straight_lines():
    assert track(2.0, LOOPING) == pytest.approx(0.0)
    assert track(4.0, LOOPING) == pytest.approx(1.0)
    assert track(3.0, LOOPING) == pytest.approx(0.5)


def test_track_repeats_every_year():
    for t in (0.0, 3.0, 5.5, 12.25, 20.9, 24.5, 27.9):
        assert track(t + YEAR, LOOPING) == pytest.approx(track(t, LOOPING))


def test_track_before_its_first_key_runs_on_from_the_end_of_the_last_year():
    # at 1 s the track is 29 s into its run, on the way down from 1 at 4 s to 0 at 30 s
    assert track(1.0, LOOPING) == pytest.approx(1.0 - (29.0 - 4.0) / 26.0)


def test_year_is_the_length_of_the_scenes_loop():
    assert YEAR == LOOP


@pytest.mark.parametrize(("turn", "cold"), TRACKS)
def test_season_shares_are_float32_and_add_up_to_one(turn, cold):
    for t in np.arange(0.0, YEAR, 0.05):
        mix = season_mix(float(t), turn, cold)
        assert mix.dtype == np.float32 and mix.shape == (3,)
        assert mix.min() >= -1e-6
        assert mix.sum() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize(("turn", "cold"), TRACKS)
def test_each_season_owns_its_part_of_the_year(turn, cold):
    summer, autumn, winter = (season_mix(t, turn, cold) for t in (2.0, 10.5, 17.0))
    assert np.allclose(summer, SUMMER) and np.allclose(autumn, AUTUMN)
    assert np.allclose(winter, WINTER)


@pytest.mark.parametrize(("turn", "cold"), TRACKS)
def test_season_shares_repeat_every_year(turn, cold):
    for t in (0.3, 6.1, 13.2, 20.7, 23.4, 27.8):
        assert np.allclose(season_mix(t, turn, cold), season_mix(t + YEAR, turn, cold), atol=1e-6)


def test_the_water_and_the_shafts_change_season_at_their_own_moments():
    # the shafts reach autumn's strength before the water reaches autumn's colours, and the water
    # chills for winter before the shafts dim
    assert season_mix(6.0, SHAFT_TURN, SHAFT_COLD)[1] > season_mix(6.0, WATER_TURN, WATER_COLD)[1]
    assert season_mix(13.0, WATER_TURN, WATER_COLD)[2] > season_mix(13.0, SHAFT_TURN, SHAFT_COLD)[2]


# ---- colour tables by row ---------------------------------------------------------
def test_by_row_returns_the_tables_colours_at_their_rows_for_each_season():
    rows = (10, 20)
    tables = (((0, 0, 0), (255, 255, 255)), ((255, 0, 0), (255, 0, 0)), ((0, 0, 255), (0, 255, 0)))
    out = by_row(rows, tables, [10, 20])
    assert out.dtype == np.float32 and out.shape == (3, 2, 3)
    assert np.allclose(out[0], [[0, 0, 0], [1, 1, 1]])
    assert np.allclose(out[1], [[1, 0, 0], [1, 0, 0]])
    assert np.allclose(out[2], [[0, 0, 1], [0, 1, 0]])


def test_by_row_joins_rows_with_straight_lines_and_holds_the_ends():
    tables = (((0, 0, 0), (255, 100, 0)),) * 3
    out = by_row((10, 20), tables, [5, 15, 25])
    assert np.allclose(out[0], [[0, 0, 0], [0.5, 100 / 510, 0], [1, 100 / 255, 0]])


def test_water_tables_are_whole_for_every_season_and_stay_in_range():
    assert len(WATER) == 3
    for table in WATER:
        assert len(table) == len(WATER_ROWS)
        assert np.min(table) >= 0 and np.max(table) <= 255
    assert list(WATER_ROWS) == sorted(WATER_ROWS)


# ---- shafts of light --------------------------------------------------------------
def test_shaft_cover_is_full_inside_a_band_and_half_on_each_edge_dot():
    cover = cover_across(ONE_BAND)
    assert np.all(cover[11:20] == 1.0)
    assert cover[10] == pytest.approx(0.5) and cover[20] == pytest.approx(0.5)
    assert not cover[:10].any() and not cover[21:].any()


def test_shaft_cover_fades_in_over_shaft_fade_rows_below_the_top():
    band = ((10.0, 0.0, 20.0, 0.0, 80.0, 1.0),)
    rows = np.arange(78.0, 95.0, dtype=np.float32)
    cover = shaft_cover(np.full_like(rows, 15.0), rows, band)
    assert not cover[rows <= 80.0].any()
    assert cover[rows == 80.0 + SHAFT_FADE / 2][0] == pytest.approx(0.5)
    assert np.all(cover[rows >= 80.0 + SHAFT_FADE] == 1.0)


def test_shaft_cover_scales_with_weight_and_the_stronger_band_wins_where_they_meet():
    weak = ((10.0, 0.0, 20.0, 0.0, 0.0, 0.5),)
    both = weak + ((15.0, 0.0, 25.0, 0.0, 0.0, 0.9),)
    assert cover_across(weak)[15] == pytest.approx(0.5)
    cover = cover_across(both)
    assert cover[12] == pytest.approx(0.5)
    assert cover[17] == pytest.approx(0.9)  # not 0.5 + 0.9
    assert cover[22] == pytest.approx(0.9)


def test_shaft_cover_leans_with_the_slope_of_its_edges():
    band = ((10.0, 1.0, 20.0, 1.0, 0.0, 1.0),)  # moves one column right for every row down
    here, below = cover_across(band), cover_across(band, SHAFT_ROW + 5)
    assert here[12] == 1.0 and below[12] == 0.0
    assert here[24] == 0.0 and below[24] == 1.0


def test_shaft_cover_stays_in_the_unit_range_as_float32_on_the_canvas():
    cover = shaft_cover(X, Y)
    assert cover.dtype == np.float32 and cover.shape == X.shape
    assert cover.min() >= 0.0 and cover.max() <= 1.0
    assert cover.max() == 1.0


def test_no_shaft_shows_above_the_gap_in_the_leaves():
    assert not shaft_cover(X, Y)[:36].any()


def test_the_main_band_widens_towards_the_near_shore():
    def width(row):
        across = np.arange(70.0, 135.0, dtype=np.float32)
        return float(shaft_cover(across, np.full_like(across, row)).sum())

    assert width(110.0) > width(60.0) + 3.0


# ---- the sun's glare --------------------------------------------------------------
def test_glare_field_is_a_bell_that_peaks_at_its_centre_and_is_even_on_both_sides():
    x = np.array([30.0, 40.0, 50.0], np.float32)
    field = glare_field(x, np.full(3, 100.0, np.float32), CORE, NOTHING, NOTHING)
    assert field.dtype == np.float32
    assert field[1] == pytest.approx(1.0)
    assert field[0] == pytest.approx(np.exp(-1.0)) and field[2] == pytest.approx(field[0])


def test_glare_field_halo_adds_to_the_core_and_reaches_further():
    x, y = np.array([60.0], np.float32), np.array([104.0], np.float32)
    core_only = glare_field(x, y, CORE, NOTHING, NOTHING)
    assert glare_field(x, y, CORE, HALO, NOTHING)[0] > core_only[0] + 0.1


def test_glare_field_is_nearly_nothing_far_from_the_sun():
    field = glare_field(X, Y, CORE, HALO, NOTHING)
    assert field[0, 0] < 1e-3 and field[0, -1] < 1e-3


@pytest.mark.parametrize("season", (0, 1))
def test_the_glare_of_summer_and_autumn_peaks_low_on_the_left_of_the_lake(season):
    core, halo, column, _ = GLARES[season]
    field = glare_field(X, Y, core, halo, column)
    row, col = np.unravel_index(field.argmax(), field.shape)
    assert 95 <= row <= 106 and 38 <= col <= 50


@pytest.mark.parametrize("step", (STREAK_STEP, SHIMMER_STEP))
def test_drift_has_unit_spread_in_float32_and_is_the_same_each_time(step):
    field = drift(X, Y, 3.3, 5, step)
    assert field.dtype == np.float32 and np.array_equal(field, drift(X, Y, 3.3, 5, step))
    assert float(field.mean()) == pytest.approx(0.0, abs=0.15)
    assert float(field.std()) == pytest.approx(1.0, abs=0.12)


def test_drift_melts_from_one_pattern_into_the_next_with_no_jump():
    # across a whole pattern's life the noise moves in small steps, never in a jump
    times = np.linspace(0.0, 2 * STREAK_STEP[2], 41)
    frames = [drift(X, Y, t, 5, STREAK_STEP) for t in times]
    gaps = [float(np.abs(b - a).mean()) for a, b in zip(frames, frames[1:], strict=False)]
    assert max(gaps) < 3.0 * float(np.mean(gaps))
    assert not np.array_equal(frames[0], frames[-1])


def test_drift_joins_up_where_the_year_ends_and_begins_again():
    just_before = drift(X, Y, YEAR - 1e-3, 5, STREAK_STEP)
    start = drift(X, Y, 0.0, 5, STREAK_STEP)
    assert float(np.abs(just_before - start).mean()) < 0.05
    assert np.array_equal(drift(X, Y, 4.2 + YEAR, 5, STREAK_STEP), drift(X, Y, 4.2, 5, STREAK_STEP))


def test_drift_changes_with_the_seed():
    assert not np.array_equal(drift(X, Y, 3.3, 5, STREAK_STEP), drift(X, Y, 3.3, 6, STREAK_STEP))


def test_drift_gives_the_same_noise_with_or_without_a_cache_of_patterns():
    cache: dict = {}
    first = drift(X, Y, 3.3, 5, STREAK_STEP, cache)
    assert len(cache) == 2  # the pattern now showing and the next one
    assert np.array_equal(first, drift(X, Y, 3.3, 5, STREAK_STEP))
    assert np.array_equal(drift(X, Y, 3.3, 5, STREAK_STEP, cache), first)
    assert len(cache) == 2


def test_flicker_mixes_streaks_and_shimmer_to_about_unit_spread_in_float32():
    field = flicker(X, Y, 3.3, 5)
    assert field.dtype == np.float32
    assert float(field.std()) == pytest.approx(1.0, abs=0.15)


def test_flicker_streaks_run_along_the_rows_so_neighbours_in_a_row_agree_more_than_in_a_column():
    field = flicker(X, Y, 7.0, 5)
    along_rows = float(np.abs(np.diff(field, axis=1)).mean())
    along_columns = float(np.abs(np.diff(field, axis=0)).mean())
    assert along_rows * 1.5 < along_columns


def test_flicker_is_dealt_anew_over_time_but_stays_the_same_within_an_instant():
    assert np.array_equal(flicker(X, Y, 7.0, 5), flicker(X, Y, 7.0 + YEAR, 5))
    assert not np.array_equal(flicker(X, Y, 7.0, 5), flicker(X, Y, 7.4, 5))


def test_flicker_glitters_anew_with_each_tenth_of_a_second_yet_moves_smoothly_between():
    # Arrange
    now = flicker(X, Y, 7.03, 5).ravel()

    # Act
    soon = flicker(X, Y, 7.04, 5).ravel()
    next_frame = flicker(X, Y, 7.13, 5).ravel()

    # Assert: the target glare keeps 0.54 of its grain from one tenth of a second to the next
    assert np.corrcoef(now, soon)[0, 1] > 0.9
    assert np.corrcoef(now, next_frame)[0, 1] < 0.8


def test_the_glare_level_loops_and_swells_in_summer_and_all_but_goes_in_winter():
    assert GLARE_LEVEL[0][0] == 0.0 and GLARE_LEVEL[-1][0] == YEAR
    assert GLARE_LEVEL[0][1] == GLARE_LEVEL[-1][1]
    summer, autumn, winter = (track(t, GLARE_LEVEL) for t in (5.0, 10.5, 17.5))
    assert summer > 1.0 > autumn > 0.5 and winter < 0.1
    assert min(level for _, level in GLARE_LEVEL) >= 0.0


# ---- sparkles ---------------------------------------------------------------------
def lake_dots(lakeside):
    ys, xs = np.nonzero(lakeside.water)
    return xs.astype(np.float32), ys.astype(np.float32)


def test_sparkle_odds_are_running_totals_that_end_at_one_for_every_season(lakeside):
    odds = sparkle_odds(*lake_dots(lakeside))
    assert odds.shape == (3, lakeside.water.sum())
    assert np.all(np.diff(odds, axis=1) >= 0.0)
    assert np.all(odds[:, -1] == 1.0) and np.all(odds[:, 0] > 0.0)


def test_sparkle_odds_favour_the_glare_over_the_far_right_of_the_lake(lakeside):
    xs, ys = lake_dots(lakeside)
    share = np.diff(sparkle_odds(xs, ys)[0], prepend=0.0)
    glare = share[(xs == 45) & (ys == 106)][0]
    far = share[(xs == 105) & (ys == 90)][0]
    assert glare > 5 * far


def test_the_scene_lists_every_dot_of_water_with_odds_for_each_season(lakeside):
    cells = lakeside.glints
    assert len(cells["x"]) == len(cells["y"]) == lakeside.water.sum()
    assert lakeside.water[cells["y"], cells["x"]].all()
    assert cells["odds"].shape == (3, len(cells["x"]))


def test_slot_of_counts_tenths_of_a_second_without_rounding_slips():
    times = (0.0, 0.05, 0.1, 0.3, 0.7, 1.0, 20.9, 27.9)
    assert [slot_of(t) for t in times] == [0, 0, 1, 3, 7, 10, 209, 279]


def test_a_year_holds_a_whole_number_of_slots_and_the_slots_repeat():
    assert YEAR / SLOT == pytest.approx(round(YEAR / SLOT))
    for t in (0.0, 1.3, 9.9, 20.95, 27.95):
        assert slot_of(t + YEAR) == slot_of(t)
    assert slot_of(YEAR - 1e-3) == round(YEAR / SLOT) - 1


def test_sparkles_return_a_pick_and_an_alpha_for_each_one_inside_their_ranges(lakeside):
    odds = sparkle_odds(*lake_dots(lakeside))
    pick, alpha = sparkles(odds, SUMMER, 3.3, 300, 7)
    assert pick.shape == alpha.shape == (300,)
    assert pick.min() >= 0 and pick.max() < odds.shape[1]
    assert alpha.dtype == np.float32 and alpha.min() >= 0.5 and alpha.max() <= 0.95


def test_sparkles_without_a_count_return_nothing(lakeside):
    odds = sparkle_odds(*lake_dots(lakeside))
    pick, alpha = sparkles(odds, SUMMER, 3.3, 0, 7)
    assert len(pick) == len(alpha) == 0


def test_sparkles_stay_put_within_a_slot_move_between_slots_and_repeat_each_year(lakeside):
    odds = sparkle_odds(*lake_dots(lakeside))
    first = sparkles(odds, SUMMER, 3.31, 200, 7)
    same = sparkles(odds, SUMMER, 3.34, 200, 7)
    later = sparkles(odds, SUMMER, 3.41, 200, 7)
    next_year = sparkles(odds, SUMMER, 3.31 + YEAR, 200, 7)
    assert np.array_equal(first[0], same[0]) and np.array_equal(first[1], same[1])
    assert not np.array_equal(first[0], later[0])
    assert np.array_equal(first[0], next_year[0])


def test_sparkles_crowd_into_the_glare_in_summer_more_than_in_winter(lakeside):
    xs, ys = lake_dots(lakeside)
    odds = sparkle_odds(xs, ys)
    summer = share_in_glare(sparkles(odds, SUMMER, 3.3, 4000, 7)[0], xs, ys)
    winter = share_in_glare(sparkles(odds, WINTER, 3.3, 4000, 7)[0], xs, ys)
    assert summer > winter + 0.1


def test_sparkles_in_the_middle_of_two_seasons_fall_between_them(lakeside):
    xs, ys = lake_dots(lakeside)
    odds = sparkle_odds(xs, ys)
    halves = np.array([0.5, 0.0, 0.5], np.float32)
    summer = share_in_glare(sparkles(odds, SUMMER, 3.3, 4000, 7)[0], xs, ys)
    winter = share_in_glare(sparkles(odds, WINTER, 3.3, 4000, 7)[0], xs, ys)
    middle = share_in_glare(sparkles(odds, halves, 3.3, 4000, 7)[0], xs, ys)
    assert winter < middle < summer


# ---- the lake in the scene --------------------------------------------------------
@pytest.mark.parametrize(("season", "times"), list(enumerate(SETTLED)))
def test_clear_water_takes_the_colours_of_the_seasons_table(lakeside, season, times):
    # row 96 lies at a knot of the table; dots 109 to 113 there lie off the shafts and the glare;
    # the median over five moments drops the odd sparkle
    frames = [lit_lake(lakeside, t)[96, 109:114] for t in times]
    expected = by_row(WATER_ROWS, WATER, [96])[season, 0]
    assert np.allclose(np.median(frames, axis=0), expected, atol=1e-5)


@pytest.mark.parametrize("t", (2.0, 10.0, 17.0))
def test_the_water_is_darker_near_the_shore_than_in_the_middle_in_every_season(lakeside, t):
    frames = [lit_lake(lakeside, t + d) for d in (0.0, 0.1, 0.2, 0.3, 0.4)]
    middle = luminance(np.median([f[96, 109:114] for f in frames], axis=0)).mean()
    shore = luminance(np.median([f[110, 92:101] for f in frames], axis=0)).mean()
    assert shore < middle - 0.05


def test_the_glare_lights_the_water_in_summer_and_leaves_winter_dull(lakeside):
    def glare_over_water(t):
        lum = luminance(lit_lake(lakeside, t))
        return float(lum[98:107, 38:51].mean() - lum[98:107, 80:93].mean())

    assert glare_over_water(3.3) > 0.25
    assert glare_over_water(17.0) < 0.1


@pytest.mark.parametrize("t", (3.3, 10.5, 17.0))
def test_shafts_light_the_far_rows_inside_their_band_and_nowhere_else(lakeside, t):
    img = lit_lake(lakeside, t)
    # the main band crosses row 50 between columns 75 and 81
    assert img[50, 78].min() > 0.03
    assert not img[50, 70].any() and not img[50, 86].any()


def test_shafts_are_fainter_in_winter_but_not_gone(lakeside):
    summer, winter = (lit_lake(lakeside, t)[50, 78].mean() for t in (3.3, 17.0))
    assert 0.03 < winter < summer


def test_the_lake_is_the_same_each_year_and_each_time_it_is_drawn(lakeside):
    a, b, c = (lit_lake(lakeside, t) for t in (3.25, 3.25, 3.25 + LOOP))
    assert a.dtype == np.float32 and np.array_equal(a, b) and np.array_equal(a, c)


def test_the_caption_counts_more_sparkles_than_are_drawn_when_the_sun_is_high(lakeside):
    img = lakeside.sparkle(np.zeros((H, W, 3), np.float32), 5.25, SUMMER)
    drawn = int((img.sum(axis=-1) > 0).sum())
    assert lakeside.stats["sparkles"] > SPARKLE_CAP >= drawn > 0.5 * SPARKLE_CAP


def test_every_sparkle_counted_is_drawn_when_there_are_few(lakeside):
    img = lakeside.sparkle(np.zeros((H, W, 3), np.float32), 17.5, WINTER)
    counted = lakeside.stats["sparkles"]
    assert 0 < counted < SPARKLE_CAP
    assert 0.6 * counted <= int((img.sum(axis=-1) > 0).sum()) <= counted
