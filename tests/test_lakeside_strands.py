"""The willow's strands: how they are laid out, lit, swayed and emptied.

These are the pure helpers behind the lakeside scene; the scene itself is tested elsewhere.
"""

import numpy as np
import pytest

from dotscape.scenes import lakeside_strands as ls

W = 135
CROWN_ROW = 40.0
LIMB_ROW = 50.0
SEED = 7


@pytest.fixture(scope="module")
def strands():
    crown = np.full(W, CROWN_ROW, np.float32)
    lower = np.full(W, LIMB_ROW, np.float32)
    return ls.all_strands(SEED, crown, lower)


@pytest.fixture(scope="module")
def grown():
    crown = np.full(W, CROWN_ROW, np.float32)
    lower = np.full(W, LIMB_ROW, np.float32)
    return ls.grow_strands(SEED, crown, lower)


def test_every_strand_hangs_downwards_and_all_arrays_have_one_entry_per_strand(strands):
    n = len(strands.x0)
    assert all(len(a) == n for a in strands)
    assert (strands.tip > strands.top).all()


def test_cluster_strands_start_just_under_the_low_limb(strands):
    cluster = strands.x0 >= 98.0
    assert cluster.any()
    assert np.allclose(strands.top[cluster], LIMB_ROW + 1.5)


def test_curtain_leaves_start_above_the_strand_but_only_under_the_crown(strands):
    curtain = strands.leafy & (strands.x0 < ls.CURTAIN_END)
    assert (strands.lead[curtain] <= strands.top[curtain]).all()
    assert (strands.lead[curtain] <= CROWN_ROW - 3.0).all()


def test_rows_of_lists_each_row_of_a_strand_once_from_the_first_row_down(strands):
    which, row = ls.rows_of(strands, strands.top)
    for k in (0, 5, 20):
        rows = row[which == k]
        assert rows[0] == np.ceil(strands.top[k])
        assert rows[-1] == np.floor(strands.tip[k])
        assert (np.diff(rows) == 1).all()


def test_spine_keeps_to_the_columns_it_is_given_within_the_wobble(strands):
    which, row = ls.rows_of(strands, strands.top)
    x = ls.spine(strands, which, row, SEED)
    first = np.flatnonzero(np.r_[True, np.diff(which) != 0])
    assert np.abs(x[first] - strands.x0[which[first]]).max() <= 0.6
    assert np.isfinite(x).all()


def test_grown_strands_are_deterministic(grown):
    again = ls.grow_strands(
        SEED, np.full(W, CROWN_ROW, np.float32), np.full(W, LIMB_ROW, np.float32)
    )
    for key in ("x", "y", "fall", "tint", "alpha"):
        assert np.array_equal(grown[0][key], again[0][key])
    assert np.array_equal(grown[1], again[1])
    assert np.array_equal(grown[2], again[2])


def test_grown_strands_give_one_shade_and_one_top_per_leaf(grown):
    dots, shade, top = grown
    n = len(dots["x"])
    assert all(len(dots[k]) == n for k in ("y", "fall", "tint", "alpha"))
    assert len(shade) == len(top) == n
    assert dots["tint"].shape == (n, 3)
    assert shade.dtype == np.float32
    assert shade.min() >= 0.0 and shade.max() <= 1.0
    assert (dots["y"] >= CROWN_ROW - 8.0).all()  # none hang above the crown's edge


def test_leaves_thin_out_towards_the_tips(grown):
    rows = grown[0]["y"]
    near_top = np.count_nonzero((rows >= 55) & (rows < 65))
    near_tips = np.count_nonzero((rows >= 90) & (rows < 100))
    assert near_tips < near_top


def test_leaves_fall_in_one_order_covering_every_leaf_once(grown):
    fall = grown[0]["fall"]
    assert fall.min() >= 0.0 and fall.max() <= 1.0
    assert abs(float(np.mean(fall)) - 0.5) < 0.02  # spread evenly, so a share is a share


def test_tips_lose_their_leaves_before_the_tops(grown):
    dots, _, top = grown
    depth = dots["y"] - top
    first_to_go = dots["fall"] > 0.8
    last_to_go = dots["fall"] < 0.2
    assert depth[first_to_go].mean() > depth[last_to_go].mean()


def test_each_leaf_strays_from_the_ramp_within_bounds_and_the_tips_let_more_light_through():
    n = 4000
    x = np.linspace(0.0, 60.0, n, dtype=np.float32)
    y = np.linspace(40, 100, n).astype(int)
    shallow, deep = np.full(n, 0.2, np.float32), np.full(n, 0.95, np.float32)
    tint, near_top = ls.leaf_tint(x, y, shallow, SEED)
    _, near_tip = ls.leaf_tint(x, y, deep, SEED)
    assert tint.shape == (n, 3) and tint.dtype == np.float32
    assert np.abs(tint).max() <= 0.5
    assert tint.std(axis=0).min() > 0.2  # every channel varies from leaf to leaf
    assert (near_top == 1.0).all()  # the upper half of a strand is solid
    assert near_tip.max() <= 1.0 and near_tip.min() >= 1.0 - 1.5 * ls.TIP_CLEAR
    assert near_tip.mean() < near_top.mean()


def test_a_leaf_keeps_its_own_tint_and_opacity_wherever_it_is_asked_for():
    x, y, u = np.array([12.3, 40.1], np.float32), np.array([60, 80]), np.array([0.3, 0.9])
    first = ls.leaf_tint(x, y, u.astype(np.float32), SEED)
    again = ls.leaf_tint(x[::-1], y[::-1], u[::-1].astype(np.float32), SEED)
    assert np.array_equal(first[0], again[0][::-1])
    assert np.array_equal(first[1], again[1][::-1])


def test_tint_spreads_in_blue_in_summer_and_every_way_in_autumn():
    summer, autumn = ls.tint_scale(0.0), ls.tint_scale(1.0)
    assert summer.shape == autumn.shape == (3,)
    assert summer[2] > 2.0 * max(summer[0], summer[1])
    assert autumn.min() > summer[:2].max()
    midway = ls.tint_scale(0.5)
    assert np.allclose(midway, (summer + autumn) / 2)


def test_leaves_let_through_less_of_the_background_once_they_turn():
    alpha = np.linspace(0.4, 1.0, 7, dtype=np.float32)
    assert np.allclose(ls.opacity(alpha, 0.0), alpha)
    turned = ls.opacity(alpha, 1.0)
    assert (turned >= alpha).all() and turned.max() <= 1.0
    assert turned[-1] == 1.0  # a solid leaf stays solid
    assert turned[0] < 1.0  # a thin one is not made solid


def test_leaves_kept_runs_from_all_to_none_and_never_rises_as_foliage_drops():
    foliage = np.linspace(1.0, 0.0, 50)
    kept = np.array([ls.leaves_kept(f) for f in foliage])
    assert kept[0] == 1.0 and kept[-1] == 0.0
    assert (np.diff(kept) <= 1e-12).all()


def test_strands_empty_sooner_than_the_crown():
    # the crown keeps `foliage` of its leaves; the strands must be down to less by mid autumn
    assert ls.leaves_kept(0.5) < 0.5


def test_strands_leaf_out_in_spring_later_than_the_foliage_rises_and_never_fall_again():
    foliage = np.linspace(0.0, 1.0, 50)
    kept = np.array([ls.leaves_kept(f, spring=True) for f in foliage])
    assert kept[0] == 0.0 and kept[-1] == 1.0
    assert (np.diff(kept) >= -1e-12).all()
    assert ls.leaves_kept(0.6, spring=True) < ls.leaves_kept(0.6)  # later than they fell


def test_bare_strands_show_only_once_the_leaves_thin():
    assert ls.bare_shown(1.0) == 0.0
    assert ls.bare_shown(0.0) == 1.0
    assert 0.0 < ls.bare_shown(0.45) < 1.0


def test_bare_strands_hide_as_the_new_leaves_come_in_spring():
    assert ls.bare_shown(0.0, spring=True) == 1.0
    assert ls.bare_shown(1.0, spring=True) == 0.0
    assert ls.bare_shown(0.8, spring=True) == pytest.approx(1.0 - ls.leaves_kept(0.8, True))


def test_bare_strands_have_one_tone_and_top_per_dot_and_hang_from_their_top():
    crown = np.full(W, CROWN_ROW, np.float32)
    lower = np.full(W, LIMB_ROW, np.float32)
    bare = ls.bare_strands(SEED, crown, lower)
    n = len(bare["x"])
    assert n > 0
    assert all(len(bare[k]) == n for k in ("y", "top", "tone"))
    assert (bare["y"] >= np.ceil(bare["top"])).all()
    assert bare["tone"].min() >= 0.0 and bare["tone"].max() <= 1.0
    assert bare["tone"].std() > 0.1  # light and dark stretches


def test_cluster_skeletons_follow_the_low_limb_however_low_it_hangs():
    crown = np.full(W, CROWN_ROW, np.float32)
    high = ls.bare_strands(SEED, crown, np.full(W, 50.0, np.float32))
    low = ls.bare_strands(SEED, crown, np.full(W, 70.0, np.float32))
    tops_high = high["top"][high["x"] >= 98.0]
    tops_low = low["top"][low["x"] >= 98.0]
    assert tops_low.min() == pytest.approx(tops_high.min() + 20.0)
    assert (low["y"] >= np.ceil(low["top"])).all()


def test_sway_gives_whole_columns_that_follow_the_wind_more_lower_down():
    dots = {"x": np.full(3, 20.0, np.float32), "y": np.array([40, 60, 100])}
    top = np.full(3, 40.0)
    still = ls.sway(dots, top, 0.0, 1.0)
    windy = ls.sway(dots, top, 1.0, 3.0)
    assert np.issubdtype(still.dtype, np.integer)
    assert (still == 20).all()
    assert windy[0] == 20  # the top does not move
    assert windy[2] - 20 > windy[1] - 20 >= 0  # the lower end swings furthest


def test_sway_is_mirrored_by_the_wind_and_leaves_the_tops_alone():
    dots = {"x": np.full(2, 30.0, np.float32), "y": np.array([40, 90])}
    top = np.full(2, 40.0)
    right = ls.sway(dots, top, 1.0, 2.0)
    left = ls.sway(dots, top, -1.0, 2.0)
    assert right[0] == left[0] == 30
    assert right[1] - 30 == 30 - left[1]
