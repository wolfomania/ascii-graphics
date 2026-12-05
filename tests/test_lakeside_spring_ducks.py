"""Spring's duck brood: where the birds swim, when they are seen, and how they leave the lake."""

import numpy as np
import pytest

from dotscape.scenes import lakeside_spring_ducks as ducks
from dotscape.scenes.lakeside import LOOP, W

H = 162


def lake(value=0.4):
    return np.full((H, W, 3), value, np.float32)


# ---- the sprites ----------------------------------------------------------------------
@pytest.mark.parametrize(("bird", "size"), [(ducks.MOTHER, (9, 20)), (ducks.DUCKLING, (4, 7))])
def test_a_sprite_has_a_colour_and_a_coverage_for_each_dot_in_range(bird, size):
    colour, cover = bird
    assert cover.shape == size and colour.shape == (*size, 3)
    assert colour.dtype == cover.dtype == np.float32
    assert 0.0 <= colour.min() and colour.max() <= 1.0
    assert 0.0 <= cover.min() and cover.max() == pytest.approx(1.0)


def test_the_mother_is_bigger_than_a_duckling_and_has_an_orange_bill():
    assert ducks.MOTHER[1].sum() > 3 * ducks.DUCKLING[1].sum()
    colour, cover = ducks.MOTHER
    seen = colour[cover > 0.2]
    assert (
        seen[:, 0] - seen[:, 2]
    ).max() > 0.4  # one dot at least is far redder than blue: the bill


def test_blit_draws_a_sprite_where_asked_and_clips_it_at_the_canvas_edge():
    img = lake()
    ducks.blit(img, ducks.DUCKLING, 10, 20)
    assert (img[20:24, 10:17] != 0.4).any()
    assert (img[:20] == 0.4).all() and (img[:, :10] == 0.4).all()

    cut = lake()
    ducks.blit(cut, ducks.DUCKLING, -4, 20)  # only the right half is on the canvas
    assert (cut[20:24, :3] != 0.4).any()
    ducks.blit(cut, ducks.DUCKLING, -40, 20)  # none of it is
    ducks.blit(cut, ducks.DUCKLING, W + 5, 20)


def test_a_wake_is_a_v_that_trails_behind_a_bird_that_faces_right():
    dx, dy, alpha = ducks.vee(ducks.WAKE_ARMS)
    assert (dx < 0).all() and (alpha > 0).all()
    assert len(dx) == 2 * ducks.WAKE_ARMS[0]
    assert dy.min() < 0 < dy.max()  # one arm on each side
    assert (np.diff(alpha[: ducks.WAKE_ARMS[0]]) < 0).all()  # the ripples fade with distance


# ---- the swim -------------------------------------------------------------------------
def test_the_mother_crosses_the_lake_from_left_to_right_at_a_steady_pace():
    t = np.arange(ducks.FIRST, ducks.FIRST + 5.0, 0.5)
    x = np.array([ducks.column(s) for s in t])
    assert (np.diff(x) > 0).all()
    assert np.diff(x) == pytest.approx(ducks.SPEED * 0.5)
    assert ducks.column(ducks.FIRST) == ducks.START


def test_each_bird_bobs_a_little_around_its_waterline():
    rows = np.array([ducks.row(t) for t in np.arange(ducks.FIRST, ducks.FIRST + 8, 0.1)])
    assert abs(rows - ducks.ROW).max() <= ducks.BOB[0] + 1e-9
    assert rows.max() - rows.min() > 1.0


def test_nothing_is_drawn_before_the_family_swims_in_or_after_it_has_gone():
    for t in (0.0, 10.0, 20.9, ducks.FIRST - 1e-3, 27.9, 27.99, LOOP - 1 / 30):
        img = lake()
        assert ducks.swim(img, t) == 0
        assert (img == 0.4).all()


def test_the_whole_family_has_gone_before_the_year_ends_so_the_loop_closes():
    # the last duckling's V is the last thing on the lake: it must be past the trunk by 27.9 s
    assert ducks.column(27.9 - ducks.LAGS[-1]) >= ducks.STOP + ducks.REACH[1]
    assert not ducks.in_view(27.9)


def test_the_birds_are_all_on_the_water_halfway_across():
    img = lake()
    seen = ducks.swim(img, 24.5)
    assert seen == 1 + len(ducks.LAGS)
    assert (img != 0.4).any()


def test_the_ducklings_follow_the_mother_in_a_line_one_after_another():
    t = 24.5
    columns = [ducks.column(t)] + [ducks.column(t - lag) for lag in ducks.LAGS]
    assert columns == sorted(columns, reverse=True)
    gaps = -np.diff(columns)
    assert gaps.min() > 7  # the sprites do not overlap: a duckling is 7 dots wide


def test_the_mother_is_hidden_behind_the_trunk_before_she_stops_being_drawn(lakeside):
    rows = slice(int(ducks.ROW) - 5, int(ducks.ROW) + 5)
    trunk_edge = lakeside.trunk_x[rows].min()
    assert ducks.STOP - 10 >= trunk_edge  # her tail is behind the trunk when she is dropped


def test_a_wake_thins_out_once_its_bird_is_behind_the_trunk():
    near, gone = lake(0.0), lake(0.0)
    ducks.ripples(near, ducks.WAKE, ducks.STOP - 2, 98.0, ducks.REACH[0])
    ducks.ripples(gone, ducks.WAKE, ducks.STOP + ducks.REACH[0] - 1, 98.0, ducks.REACH[0])
    assert near.sum() > 5 * gone.sum()
    far = lake(0.0)
    ducks.ripples(far, ducks.WAKE, ducks.STOP + ducks.REACH[0] + 3, 98.0, ducks.REACH[0])
    assert (far == 0.0).all()


def test_the_scene_draws_the_family_in_spring_and_not_in_any_other_season(lakeside):
    lakeside.draw(24.5)
    assert lakeside.stats["ducks"] == 1 + len(ducks.LAGS)
    for t in (3.0, 9.0, 16.0, 20.0, 27.95):
        lakeside.draw(t)
        assert "ducks" not in lakeside.stats
