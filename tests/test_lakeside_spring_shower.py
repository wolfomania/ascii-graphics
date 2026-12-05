"""Spring's sun shower: when it rains, where the streaks and rings fall, and the faint rainbow."""

import numpy as np
import pytest

from dotscape.scenes import lakeside_spring_shower as shower
from dotscape.scenes.lakeside import LAKE_END, LOOP, WATER, W

H = 162


def canvas(value=0.4):
    return np.full((H, W, 3), value, np.float32)


@pytest.fixture(scope="module")
def sky():
    """A shower over a lake with one shaft of light down columns 40 to 60."""
    water = np.zeros((H, W), bool)
    water[WATER:LAKE_END, :110] = True
    beams = np.zeros((H, W), np.float32)
    beams[:, 40:60] = 1.0
    return shower.Shower(W, H, water, beams, seed=7)


# ---- the clock ------------------------------------------------------------------------
def test_there_is_no_rain_when_the_year_starts_or_ends_and_none_in_the_other_seasons():
    for t in (0.0, 5.0, 10.0, 20.0, LOOP - 1 / 30):
        assert shower.rain_level(t) == 0.0


def test_the_rain_builds_up_then_thins_out_within_its_window():
    start, end = shower.RAIN
    middle = (start + end) / 2
    assert shower.rain_level(start) == 0.0 and shower.rain_level(end) == 0.0
    assert shower.rain_level(middle) == pytest.approx(1.0)
    rising = [shower.rain_level(start + k * 0.1) for k in range(8)]
    assert rising == sorted(rising)
    falling = [shower.rain_level(end - k * 0.1) for k in range(9)]
    assert falling == sorted(falling)


def test_the_rainbow_comes_after_the_rain_has_begun_and_runs_on_into_the_next_summer():
    assert shower.BOW[0] > shower.RAIN[0]
    assert LOOP < shower.BOW[1] <= LOOP + 5.0  # a few seconds into the summer
    assert shower.bow_level(shower.BOW[0] - 0.01) == 0.0
    assert shower.bow_level(shower.BOW[1]) == 0.0
    assert max(shower.bow_level(t) for t in np.arange(25.0, 28.0, 0.05)) == pytest.approx(1.0)


def test_the_rainbow_is_still_full_when_the_year_turns_and_has_faded_a_few_seconds_in():
    for t in (LOOP - 1 / 30, 0.0, 1.0):
        assert shower.bow_level(t) == pytest.approx(1.0)
    assert 0.0 < shower.bow_level(3.0) < 1.0
    assert shower.bow_level(shower.BOW[1] - LOOP) == 0.0
    assert shower.bow_level(15.0) == 0.0


def test_the_year_turns_without_a_step_in_the_rainbow():
    assert shower.bow_level(LOOP - 1e-6) == pytest.approx(shower.bow_level(0.0), abs=1e-6)
    for t in (2.0, 3.3, 26.1, 27.9):
        assert shower.bow_level(t + LOOP) == shower.bow_level(t)  # it repeats every year


def test_the_rainbow_comes_and_goes_over_seconds_not_moments():
    frame = 1 / 30
    ts = np.arange(0.0, LOOP, frame)
    level = np.array([shower.bow_level(t) for t in ts])
    assert np.abs(np.diff(level)).max() < 0.03  # no frame changes it by as much as 3 %
    spring, summer = ts >= 20.0, ts < 10.0
    came = ts[spring & (level >= 0.95)][0] - ts[spring & (level >= 0.05)][0]
    went = ts[summer & (level >= 0.05)][-1] - ts[summer & (level >= 0.95)][-1]
    assert came >= 1.4 and went >= 1.8  # seconds from a twentieth to a full rainbow, and back
    assert (level > 0).sum() * frame >= 6.0  # and it shows for six seconds or more


# ---- the rain -------------------------------------------------------------------------
def test_no_rain_falls_outside_the_shower(sky):
    for t in (3.0, shower.RAIN[0] - 0.1, shower.RAIN[1] + 0.1, 27.9):
        img = canvas()
        assert sky.rain(img, t) == 0 and sky.ripples(img, t) == 0
        assert (img == 0.4).all()


def test_streaks_join_as_the_shower_builds_and_leave_as_it_thins(sky):
    start, end = shower.RAIN
    building = [sky.rain(canvas(), start + 0.3 * k) for k in range(1, 8)]
    thinning = [sky.rain(canvas(), end - 0.3 * k) for k in range(1, 8)]
    assert 0 < building[0] < building[-1] <= shower.STREAKS
    assert 0 < thinning[0] < thinning[-1] <= shower.STREAKS
    assert building == sorted(building) and thinning == sorted(thinning)
    assert sky.rain(canvas(), (start + end) / 2) == shower.STREAKS


def test_rain_is_brighter_in_a_shaft_of_light_than_outside_it(sky):
    t = (shower.RAIN[0] + shower.RAIN[1]) / 2
    img = canvas(0.2)
    sky.rain(img, t)
    lit = (img[:, 40:60] - 0.2).sum() / 20
    dim = (img[:, 80:100] - 0.2).sum() / 20
    assert lit > 1.5 * dim > 0


def test_rain_is_a_function_of_the_second_alone(sky):
    t = 24.7
    a, b = canvas(), canvas()
    sky.rain(a, t)
    sky.ripples(a, t)
    sky.rain(canvas(), t + 0.4)  # another second in between changes nothing
    sky.rain(b, t)
    sky.ripples(b, t)
    assert np.array_equal(a, b)


def test_the_streaks_move_on_from_one_frame_to_the_next(sky):
    t = 25.0
    before, after = canvas(0.0), canvas(0.0)
    sky.rain(before, t)
    sky.rain(after, t + 1 / 30)
    rows_before = np.nonzero(before.any(-1))[0]
    rows_after = np.nonzero(after.any(-1))[0]
    assert not np.array_equal(rows_before, rows_after)  # the drops have moved down a frame


def test_ripples_ring_only_the_water(sky):
    t = 25.0
    img = canvas(0.0)
    n = sky.ripples(img, t)
    assert 0 < n <= shower.RINGS
    touched = img.any(-1)
    assert touched.any()
    assert not touched[:WATER].any() and not touched[LAKE_END:].any()
    assert not touched[:, 110:].any()  # the water mask ends at column 110


# ---- the rainbow ----------------------------------------------------------------------
def test_the_rainbow_adds_a_faint_arc_to_the_far_hills_only(sky):
    t = 26.5
    img = canvas(0.3)
    assert sky.rainbow(img, t) == 1
    top, bottom = shower.ARC_ROWS
    added = img - 0.3
    assert (added[:top] == 0).all() and (added[bottom:] == 0).all()
    assert 0.02 < added.max() <= shower.ARC_ALPHA + 1e-6
    assert added.min() >= 0.0
    assert (added.any(-1)).sum() < 0.2 * (bottom - top) * W  # an arc, not a wash


def test_the_rainbow_is_red_on_the_outside_and_violet_inside(sky):
    img = canvas(0.0)
    sky.rainbow(img, 26.5)
    cx, cy, radius, thick = shower.ARC
    row = int(cy - radius)  # the top of the arc, straight above its centre
    column = int(cx)
    outside = img[row - 2 : row + 4, column]
    reds = outside[:, 0] - outside[:, 2]
    assert reds.argmax() < reds.argmin()  # red first going down, violet after


def test_the_rainbow_never_pushes_a_dot_past_white(sky):
    img = canvas(0.95)
    sky.rainbow(img, 26.5)
    assert img.max() <= 1.0


def test_the_rainbow_lights_the_far_hills_in_the_first_seconds_of_summer(sky):
    img = canvas(0.3)
    assert sky.rainbow(img, 1.0) == 1
    assert (img != 0.3).any()


def test_no_rainbow_shows_outside_its_window(sky):
    for t in (5.0, 15.0, 24.0, shower.BOW[0], shower.BOW[1] - LOOP, 6.0):
        img = canvas()
        assert sky.rainbow(img, t) == 0
        assert (img == 0.4).all()


def test_the_scene_draws_the_rainbow_in_the_first_seconds_of_summer_and_only_over_its_rows(
    lakeside, monkeypatch
):
    with_bow = lakeside.draw(1.0)
    monkeypatch.setattr(lakeside.spring, "rainbow", lambda img, t: img)
    without = lakeside.draw(1.0)
    changed = np.abs(with_bow - without).max(-1) > 0
    top, bottom = shower.ARC_ROWS
    assert changed.any()
    assert not changed[:top].any() and not changed[bottom:].any()


# ---- gentle ---------------------------------------------------------------------------
def test_the_shower_peaks_as_the_rainbow_starts_to_show_and_is_over_before_the_year_ends():
    assert (shower.RAIN[0] + shower.RAIN[1]) / 2 == pytest.approx(shower.BOW[0])
    assert shower.RAIN[1] < LOOP


def test_the_shower_builds_and_thins_over_seconds_not_moments():
    ts = np.arange(20.0, LOOP, 1 / 30)
    level = np.array([shower.rain_level(t) for t in ts])
    came = ts[level >= 0.9][0] - ts[level >= 0.1][0]
    went = ts[level >= 0.1][-1] - ts[level >= 0.9][-1]
    assert came >= 1.2 and went >= 1.2  # seconds from a tenth of the rain to nine tenths, and back
    assert (level > 0.05).sum() / 30 >= 3.5  # and it rains for three and a half seconds or more


def test_the_light_that_the_rain_adds_changes_by_little_from_one_frame_to_the_next(sky):
    mass = []
    for t in np.arange(shower.RAIN[0], shower.RAIN[1], 1 / 30):
        img = np.zeros((H, W, 3), np.float32)
        sky.rain(img, t)
        sky.ripples(img, t)
        mass.append(float(img.sum()))
    mass = np.array(mass)
    assert np.abs(np.diff(mass)).max() < 0.08 * mass.max()  # no frame adds or takes 8 % of the peak


def test_a_streak_or_a_ring_eases_in_as_the_shower_reaches_its_share():
    share = 0.4
    assert shower.joined(share, share) == 0.0
    assert shower.joined(share - 0.1, share) == 0.0  # not there before the shower reaches it
    eased = [shower.joined(share + k * shower.JOIN_SOFT / 4, share) for k in range(5)]
    assert eased == sorted(eased) and 0.0 < eased[1] < eased[3] < 1.0
    assert shower.joined(share + shower.JOIN_SOFT, share) == pytest.approx(1.0)


def test_the_first_drops_are_fainter_than_the_heaviest_rain():
    assert shower.brightness(0.0) == pytest.approx(shower.FIRST_DROPS) and shower.FIRST_DROPS < 0.6
    assert shower.brightness(1.0) == pytest.approx(1.0)
    assert shower.brightness(0.3) < shower.brightness(0.6)


def test_the_streaks_fall_slowly_and_each_slot_drops_a_ring_only_now_and_then():
    assert shower.FALL[0] + shower.FALL[1] <= 60.0  # rows a second at the fastest
    assert shower.RING_EVERY[0] >= 0.8  # seconds between the drops of one slot at the least
