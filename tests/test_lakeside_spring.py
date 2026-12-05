"""The spring score and the year around it: how the old thaw is stretched over the 28 s year,
how the clocks of whole turns settle onto it, and that the year closes while summer, autumn and
winter stay as they were.

Pixel colours are deliberately not checked: the picture is still being tuned.
"""

import numpy as np
import pytest

from dotscape.scenes import lakeside_light as light
from dotscape.scenes import lakeside_sky as sky
from dotscape.scenes import lakeside_spring_score as score
from dotscape.scenes import lakeside_time as clock
from dotscape.scenes.lakeside import (
    COLD,
    FINE,
    FOLIAGE,
    GLINTS,
    NAMES,
    SEASON,
    SNOW,
    season_of,
)
from dotscape.scenes.lakeside_grass import GRASS_DIM, SHADE

LOOP = clock.LOOP
GROUPS = tuple(score.SCORE)
STEP = 0.05  # seconds from one frame to the next, as in a 20 frames a second clip
# every table of keys that the scene retimes onto the new year
RETIMED = {
    "TURN_AT": sky.TURN_AT,
    "COLD_AT": sky.COLD_AT,
    "SKY": sky.SKY,
    "WATER_TURN": light.WATER_TURN,
    "WATER_COLD": light.WATER_COLD,
    "SHAFT_TURN": light.SHAFT_TURN,
    "SHAFT_COLD": light.SHAFT_COLD,
    "GLARE_LEVEL": light.GLARE_LEVEL,
    "COLD": COLD,
    "SNOW": SNOW,
    "FOLIAGE": FOLIAGE,
    "FINE": FINE,
    "GLINTS": GLINTS,
    "GRASS_DIM": GRASS_DIM,
    "SHADE": SHADE,
}
LOOPING = (light.WATER_TURN, light.WATER_COLD, light.SHAFT_TURN, light.SHAFT_COLD)


# ---- the score: where each part of the old thaw runs ---------------------------------
def test_the_score_and_the_clock_agree_on_the_old_year_and_where_the_thaw_begins():
    assert score.LEGACY == clock.LEGACY
    assert score.PIVOT == clock.THAW
    assert clock.LOOP > clock.LEGACY


@pytest.mark.parametrize("group", GROUPS)
def test_warp_keeps_every_second_before_the_thaw_of_its_group(group):
    first = score.SCORE[group][0][0]
    before = np.arange(0.0, min(score.PIVOT, first) - 0.1, 0.05)
    assert np.array_equal(score.warp(group, before), before)


@pytest.mark.parametrize("group", GROUPS)
def test_warp_never_runs_backwards(group):
    seconds = np.arange(0.0, LOOP + 3.0, 0.01)
    assert (np.diff(score.warp(group, seconds)) > 0).all()


@pytest.mark.parametrize("group", GROUPS)
def test_warp_ends_the_old_year_at_the_end_of_the_new_one(group):
    for more in (0.0, 0.5, 3.0, 20.0):
        assert score.warp(group, clock.LEGACY + more) == pytest.approx(LOOP + more)


@pytest.mark.parametrize("group", GROUPS)
def test_warp_puts_each_anchor_of_the_score_on_its_new_second(group):
    for old, new in score.SCORE[group]:
        # from the left: a thaw that is done at the old year's end jumps to LOOP on that second
        assert score.warp(group, old - 1e-9) == pytest.approx(new, abs=1e-6)


@pytest.mark.parametrize("group", GROUPS)
def test_unwarp_gives_back_the_old_second_of_each_new_one(group):
    old = np.arange(0.0, clock.LEGACY, 0.01)
    assert np.allclose(score.unwarp(group, score.warp(group, old)), old, atol=1e-9)
    done = score.SCORE[group][-1][1]  # past it the old year's last second may be held to the end
    new = np.arange(0.0, done - 0.01, 0.01)
    assert np.allclose(score.warp(group, score.unwarp(group, new)), new, atol=1e-9)


@pytest.mark.parametrize("group", GROUPS)
def test_unwarp_holds_the_old_years_end_until_the_new_year_ends_and_runs_on_after_it(group):
    assert score.unwarp(group, LOOP) == pytest.approx(clock.LEGACY)
    assert score.unwarp(group, LOOP + 2.5) == pytest.approx(clock.LEGACY + 2.5)
    before = np.arange(0.0, min(score.PIVOT, score.SCORE[group][0][0]) - 0.1, 0.05)
    assert np.array_equal(score.unwarp(group, before), before)


def test_warp_and_unwarp_give_a_float_for_a_second_and_an_array_for_an_array():
    for convert in (score.warp, score.unwarp):
        assert isinstance(convert("snow", 20.0), float)
        out = convert("snow", [19.5, 20.5, 21.5])
        assert isinstance(out, np.ndarray) and out.shape == (3,)


def test_retime_warps_the_second_of_each_key_and_keeps_the_rest_of_it():
    keys = ((3.0, 0.1, "a"), (19.5, 0.5, "b"), (20.4, 0.9, "c"), (21.4, 1.0, "d"))
    out = score.retime(keys, "snow")
    assert [key[1:] for key in out] == [key[1:] for key in keys]
    assert [key[0] for key in out] == [float(score.warp("snow", key[0])) for key in keys]
    assert out[0][0] == 3.0  # before the thaw it is left alone
    assert out[1][0] > 19.5  # in it, it is later


@pytest.mark.parametrize("keys", RETIMED.values(), ids=RETIMED)
def test_a_retimed_table_keeps_its_keys_in_order(keys):
    seconds = [key[0] for key in keys]
    assert all(later > earlier for earlier, later in zip(seconds, seconds[1:], strict=False))


@pytest.mark.parametrize("keys", LOOPING)
def test_a_looping_track_of_the_light_still_ends_a_year_after_it_starts_at_the_same_amount(keys):
    assert keys[-1][0] - keys[0][0] == pytest.approx(LOOP)
    assert keys[-1][1] == keys[0][1]


# ---- the clock: whole turns that settle onto the new year ----------------------------
def test_settle_is_0_up_to_the_thaw_and_1_by_the_end_of_the_year_and_only_ever_grows():
    seconds = np.arange(0.0, LOOP, 0.01)
    shares = clock.settle(seconds)
    assert (shares[seconds <= clock.THAW] == 0.0).all()
    assert clock.settle(LOOP - 1e-9) == pytest.approx(1.0, abs=1e-9)
    assert shares.min() >= 0.0 and shares.max() <= 1.0
    assert (np.diff(shares) >= 0.0).all()


def test_settle_has_no_slope_where_it_starts_or_where_it_ends():
    assert clock.settle(clock.THAW + 1e-3) < 1e-6
    assert 1.0 - clock.settle(LOOP - 1e-3) < 1e-6


def test_settle_gives_a_float_for_a_second_and_repeats_every_year():
    assert isinstance(clock.settle(22.0), float)
    for t in (3.0, 19.5, 25.0):
        assert clock.settle(t + LOOP) == clock.settle(t)


@pytest.mark.parametrize("n", range(1, 41))
def test_lag_is_what_the_new_year_lacks_of_a_whole_number_of_turns(n):
    assert abs(clock.lag(n)) <= 0.5
    whole = n * LOOP / clock.LEGACY + clock.lag(n)
    assert whole == pytest.approx(round(whole), abs=1e-9)


@pytest.mark.parametrize("n", [3, 5, 8, 12, 16, 20])
def test_turns_are_exactly_the_old_angle_until_the_thaw(n):
    for t in (0.0, 4.2, 12.34, clock.THAW):
        assert clock.turns(t, n) == pytest.approx(n * clock.TAU * t / clock.LEGACY, abs=1e-12)


@pytest.mark.parametrize("n", [3, 5, 8, 12, 16, 20])
def test_turns_make_a_whole_number_of_turns_by_the_end_of_the_year(n):
    # the year wraps at LOOP, so the last instant before it is where the turns must come round
    end = clock.turns(np.nextafter(LOOP, 0.0), n)
    made = (end - clock.turns(0.0, n)) / clock.TAU
    assert made == pytest.approx(round(made), abs=1e-9)
    assert round(made) == round(n * LOOP / clock.LEGACY)


def test_turns_repeat_every_year():
    for t in (3.0, 22.0):
        assert clock.turns(t + LOOP, 5) == clock.turns(t, 5)


# ---- the year: four seasons, closed, with the first three as they were -------------------
def test_the_year_is_four_seasons_of_equal_length_in_order():
    assert NAMES == ("summer", "autumn", "winter", "spring")
    assert SEASON * len(NAMES) == LOOP


@pytest.mark.parametrize(
    ("t", "season"),
    [(0.0, "summer"), (7.0, "autumn"), (14.0, "winter"), (21.0, "spring"), (27.5, "summer")],
)
def test_the_label_runs_summer_autumn_winter_spring_and_back_to_summer(lakeside, t, season):
    lakeside.draw(t)
    assert season_of(t) == season
    assert lakeside.stats["season"] == season


# these times are exact in binary, so t and t + LOOP reduce to the same moment
CLOSING = [0.0, 3.25, 7.5, 14.0, 19.5, 21.25, 22.5, 24.75, 26.25, 27.75]


@pytest.mark.parametrize("t", CLOSING)
def test_the_whole_year_repeats_exactly_after_one_loop(lakeside, t):
    now = lakeside.draw(t)
    stats_now = dict(lakeside.stats)
    a_year_on = lakeside.draw(t + LOOP)
    assert np.array_equal(now, a_year_on)
    assert lakeside.stats == stats_now


def mean_step(scene, t, later):
    """How far a dot moves on average, in light, from the frame at ``t`` to the one at ``later``."""
    return float(np.abs(scene.draw(later) - scene.draw(t)).mean())


@pytest.fixture(scope="module")
def usual_step(lakeside):
    """The median change from one frame to the next, at 28 moments spread over the year."""
    return float(np.median([mean_step(lakeside, t, t + STEP) for t in np.arange(0.5, LOOP, 1.0)]))


@pytest.mark.parametrize(
    ("t", "later"),
    [
        (LOOP - 2 * STEP, LOOP - STEP),
        (LOOP - STEP, LOOP),
        (LOOP, LOOP + STEP),
        (clock.THAW - STEP, clock.THAW),
        (clock.THAW, clock.THAW + STEP),
    ],
)
def test_no_frame_jumps_where_the_loop_closes_or_the_thaw_begins(lakeside, usual_step, t, later):
    assert mean_step(lakeside, t, later) < 3 * usual_step


class NoSpring:
    """Spring's own layers with nothing to draw: each takes the canvas and hands it back."""

    def __getattr__(self, name):
        return lambda img, t: img


# 4.5 s is the first second the rainbow, which runs on into the summer, is gone
@pytest.mark.parametrize("t", [4.5, 5.0, 9.5, 14.0, 18.5, 18.95])
def test_a_frame_before_the_thaw_is_the_same_without_any_of_springs_layers(
    lakeside, monkeypatch, t
):
    with_spring = lakeside.draw(t)
    stats = dict(lakeside.stats)
    monkeypatch.setattr(lakeside, "spring", NoSpring())
    without = lakeside.draw(t)
    assert np.array_equal(with_spring, without)
    assert lakeside.stats == stats  # none of spring's counts is in the caption yet
