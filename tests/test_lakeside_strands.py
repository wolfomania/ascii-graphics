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
LEAVES = 4000  # how many leaves the tint tests ask about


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


@pytest.fixture(scope="module")
def curtain(strands):
    """The leaves of the curtain at rest: which strand, where, how far down, how far they swing."""
    return ls.hang_curtain(strands, np.full(W, CROWN_ROW, np.float32), SEED)


@pytest.fixture(scope="module")
def covered(strands):
    """The curtain as a picture: True where a leaf hangs, rows and columns counted from 0."""
    _, rows, cols, _ = ls.curtain_dots(strands, np.full(W, CROWN_ROW, np.float32), SEED)
    inside = cols >= 0
    picture = np.zeros((rows.max() + 1, ls.CURTAIN_END), bool)
    picture[rows[inside], cols[inside]] = True
    return picture


def widths(strands, k):
    """How many columns wide ribbon `k` is at each of its rows, from its top to its tip."""
    rows = np.arange(np.ceil(strands.top[k]), np.floor(strands.tip[k]) + 1).astype(int)
    left, right = ls.ribbon_spans(strands, np.full(len(rows), k), rows, SEED)
    return right - left + 1


def tails_of(strands):
    """The ribbons that hang on below the skirt."""
    return np.flatnonzero(strands.ribbon & (strands.top > ls.SKIRT_ROW))


def cores_of(strands):
    """The ribbons that show through the skirt."""
    return np.flatnonzero(strands.ribbon & (strands.tip <= ls.SKIRT_ROW))


def test_every_strand_hangs_downwards_and_all_arrays_have_one_entry_per_strand(strands):
    n = len(strands.x0)
    assert all(len(a) == n for a in strands)
    assert (strands.tip > strands.top).all()


def test_the_curtain_has_a_ribbon_for_every_core_and_tail_and_the_stalks_carry_no_leaves(strands):
    first = len(ls.STALKS)
    assert strands.ribbon.sum() == len(ls.CORES) + len(ls.TAILS)
    assert strands.ribbon[first : first + strands.ribbon.sum()].all()
    assert not strands.leafy[:first].any()
    assert strands.bare[:first].all()
    assert not strands.bare[strands.ribbon].any()  # the curtain is only leaves
    assert strands.leafy[strands.ribbon].all()


def test_cluster_strands_start_just_under_the_low_limb(strands):
    cluster = strands.x0 >= 98.0
    assert cluster.any()
    assert np.allclose(strands.top[cluster], LIMB_ROW + 1.5)


def test_cluster_leaves_start_above_the_limb_and_all_others_where_their_strand_starts(strands):
    cluster = strands.leafy & ~strands.ribbon
    assert cluster.sum() == len(ls.CLUSTER)
    assert np.allclose(strands.lead[cluster], strands.top[cluster] - ls.CLUSTER_HEAD)
    assert np.array_equal(strands.lead[~cluster], strands.top[~cluster])


def test_cores_run_through_the_skirt_and_tails_start_where_it_ends(strands):
    cores, tails = cores_of(strands), tails_of(strands)
    assert len(cores) == len(ls.CORES) and len(tails) == len(ls.TAILS)
    assert (strands.top[cores] < ls.SKIRT_ROW).all()
    assert (strands.tip[cores] == ls.SKIRT_ROW).all()
    assert (strands.tip[tails] > ls.SKIRT_ROW).all()


def test_rows_of_lists_each_row_of_a_strand_once_from_the_first_row_down(strands):
    which, row = ls.rows_of(strands, strands.top)
    for k in (0, 5, 20):
        rows = row[which == k]
        assert rows[0] == np.ceil(strands.top[k])
        assert rows[-1] == np.floor(strands.tip[k])
        assert (np.diff(rows) == 1).all()


def test_along_runs_from_nought_at_the_top_of_a_strand_to_one_at_its_tip(strands):
    k = tails_of(strands)[2]
    top, tip = strands.top[k], strands.tip[k]
    rows = np.array([top - 5.0, (top + tip) / 2.0, tip + 5.0])
    assert np.allclose(ls.along(strands, np.full(3, k), rows), [0.0, 0.5, 1.0])


def test_spine_keeps_to_the_columns_it_is_given_within_the_wobble(strands):
    which, row = ls.rows_of(strands, strands.top)
    x = ls.spine(strands, which, row, SEED)
    first = np.flatnonzero(np.r_[True, np.diff(which) != 0])
    assert np.abs(x[first] - strands.x0[which[first]]).max() <= 0.6
    assert np.isfinite(x).all()


def test_the_skirt_starts_just_above_the_crown_and_reaches_past_the_picture(curtain, covered):
    assert curtain["y"].min() == CROWN_ROW - ls.MASS_ABOVE
    assert curtain["x"].min() == ls.MASS_FROM
    assert curtain["x"].max() < ls.CURTAIN_END
    assert covered[int(CROWN_ROW) - ls.MASS_ABOVE, 0:48].all()
    assert not covered[: int(CROWN_ROW) - ls.MASS_ABOVE].any()


def test_the_skirt_is_solid_from_the_crown_down_to_where_its_lower_edge_frays(covered):
    slit_row = ls.SLITS[0][2]
    assert covered[int(CROWN_ROW) - ls.MASS_ABOVE : slit_row, 0:48].all()


def test_the_skirt_ends_in_a_ragged_edge_along_the_measured_line():
    cols = np.arange(0, 48)
    edge = ls.skirt_edge(cols, SEED)
    assert np.abs(edge - ls.SKIRT_ROW).max() <= 2.0 * ls.SKIRT_RAGGED
    assert edge.std() > 0.5  # it is ragged, not a straight line
    assert np.array_equal(edge, ls.skirt_edge(cols, SEED))
    right = ls.skirt_edge(np.array([56]), SEED)[0]
    assert right < ls.SKIRT_ROW - 8  # the measured line climbs towards the right


def test_a_slit_runs_through_the_skirt_where_it_was_measured(covered):
    first, last, row = ls.SLITS[0]
    assert not covered[row : ls.SKIRT_ROW + 1, first : last + 1].any()
    assert covered[row : row + 2, first - 1].all()
    assert covered[row : row + 2, last + 1].all()


def test_each_core_is_solid_through_the_skirt_and_its_tail_breaks_up_below_it(strands):
    which, _, _ = ls.ribbon_cells(strands, SEED)
    for k in cores_of(strands):
        assert np.count_nonzero(which == k) == widths(strands, k).sum()
    for k in tails_of(strands):
        assert np.count_nonzero(which == k) < widths(strands, k).sum()


def test_each_tail_narrows_towards_its_tip(strands):
    tapering = [k for k in tails_of(strands) if strands.taper[k] < 1.0]
    assert len(tapering) >= 4
    for k in tapering:
        wide = widths(strands, k)
        assert wide[:2].mean() > wide[-2:].mean()


def test_every_ribbon_keeps_at_least_one_column_at_every_row(strands):
    for k in np.flatnonzero(strands.ribbon):
        assert widths(strands, k).min() >= 1


def test_each_tail_is_joined_to_the_skirt_just_above_its_first_row(strands, covered):
    for k in tails_of(strands):
        if strands.top[k] != ls.SKIRT_ROW + 1:
            continue
        which = np.full(1, k)
        left, right = ls.ribbon_spans(strands, which, np.array([ls.SKIRT_ROW + 1]), SEED)
        assert covered[ls.SKIRT_ROW, left[0] : right[0] + 1].any()


def test_each_leaf_of_the_curtain_belongs_to_the_skirt_or_to_one_ribbon(strands, curtain):
    owner = curtain["which"]
    assert set(np.unique(owner).tolist()) <= {-1, *np.flatnonzero(strands.ribbon).tolist()}
    assert (owner < 0).any() and (owner >= 0).any()
    assert curtain["u"].min() == 0.0
    assert curtain["u"].max() <= 1.0 + 1e-6


def test_grown_strands_are_deterministic(grown):
    again = ls.grow_strands(
        SEED, np.full(W, CROWN_ROW, np.float32), np.full(W, LIMB_ROW, np.float32)
    )
    for key in ("x", "y", "fall", "tint", "alpha", "gain"):
        assert np.array_equal(grown[0][key], again[0][key])
    assert np.array_equal(grown[1], again[1])
    assert np.array_equal(grown[2], again[2])


def test_grown_strands_give_one_shade_and_one_top_per_leaf(grown):
    dots, shade, top = grown
    n = len(dots["x"])
    assert all(len(dots[k]) == n for k in ("y", "fall", "tint", "alpha", "gain"))
    assert len(shade) == len(top) == n
    assert dots["tint"].shape == (n, 3)
    assert shade.dtype == np.float32
    assert shade.min() >= 0.0 and shade.max() <= 1.0
    assert dots["y"].min() == CROWN_ROW - ls.MASS_ABOVE  # none hang above the skirt's first row


def test_grown_strands_say_how_far_each_leaf_swings(grown):
    gain = grown[0]["gain"]
    assert gain.dtype == np.float32
    assert gain.min() >= 1.0 - 1e-6
    assert gain.max() == pytest.approx(max(tail[6] for tail in ls.TAILS))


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


def test_between_the_strands_the_skirt_lies_in_deeper_shade_than_the_strands_themselves(curtain):
    x = curtain["x"].astype(np.float32)
    shade = ls.leaf_shade(x, curtain["y"], curtain["u"], curtain["which"], SEED)
    low = (curtain["y"] >= 70) & (curtain["y"] <= ls.SKIRT_ROW)
    between, strand = low & (curtain["which"] < 0), low & (curtain["which"] >= 0)
    assert shade[between].mean() < shade[strand].mean() - 0.1


def spread_over(row, count=4000):
    """The shades of `count` leaves, evenly spread, after `spread_shade` for leaves at `row`."""
    shade = np.random.default_rng(3).random(count).astype(np.float32)
    return shade, ls.spread_shade(shade, np.full(count, row))


def test_spread_shade_keeps_the_order_of_the_leaves_and_fills_the_whole_range():
    shade, spread = spread_over(67)
    assert (np.diff(spread[np.argsort(shade)]) >= -1e-6).all()
    assert spread.min() == pytest.approx(0.0, abs=0.01)
    assert spread.max() == pytest.approx(1.0, abs=0.01)


def test_spread_shade_follows_the_measured_levels_at_each_measured_row():
    for row, levels in ls.SHADE_LEVELS:
        _, spread = spread_over(row)
        for at, level in zip(ls.SHADE_AT, levels, strict=True):
            assert np.quantile(spread, at / 100.0) == pytest.approx(level, abs=0.03)


def test_spread_shade_blends_the_measured_rows_between_them():
    (row_a, levels_a), (row_b, levels_b) = ls.SHADE_LEVELS[:2]
    _, spread = spread_over((row_a + row_b) / 2.0)
    half = ls.SHADE_AT.index(50)
    assert np.median(spread) == pytest.approx((levels_a[half] + levels_b[half]) / 2.0, abs=0.03)


def tinted(shade, u, rows=(40, 100)):
    """`leaf_tint` for LEAVES leaves of one shade, all at the same depth along their strands."""
    x = np.linspace(0.0, 60.0, LEAVES, dtype=np.float32)
    y = np.linspace(*rows, LEAVES).astype(int)
    return ls.leaf_tint(
        x, y, np.full(LEAVES, u, np.float32), np.full(LEAVES, shade, np.float32), SEED
    )


def test_each_leaf_strays_from_the_ramp_within_bounds():
    tint, _ = tinted(shade=0.9, u=0.2)
    assert tint.shape == (LEAVES, 3) and tint.dtype == np.float32
    assert np.abs(tint).max() <= 0.5
    assert tint.std(axis=0).min() > 0.2  # every channel varies from leaf to leaf


def test_leaves_in_the_dark_stray_less_from_the_ramp_than_light_ones():
    dark, _ = tinted(shade=0.0, u=0.2)
    light, _ = tinted(shade=0.9, u=0.2)
    assert dark.std() < 0.5 * light.std()


def test_the_tips_let_more_light_through_and_the_upper_strand_is_solid():
    _, near_top = tinted(shade=0.0, u=0.2)
    _, near_tip = tinted(shade=0.0, u=0.95)
    assert (near_top == 1.0).all()  # the upper half of a strand is solid
    assert near_tip.max() <= 1.0 and near_tip.min() >= 1.0 - 1.5 * ls.TIP_CLEAR
    assert near_tip.mean() < near_top.mean()


def test_lighter_leaves_low_in_the_skirt_are_thin_but_darker_ones_and_those_high_up_are_not():
    _, high = tinted(shade=0.9, u=0.2, rows=(36, ls.VEIL[1]))
    _, low = tinted(shade=0.9, u=0.2, rows=(70, 100))
    _, low_dark = tinted(shade=0.05, u=0.2, rows=(70, 100))
    assert (high == 1.0).all()
    assert low.min() >= 1.0 - ls.VEIL[0] - 1e-6
    assert low.mean() < 0.95
    assert (low_dark == 1.0).all()


def test_a_leaf_keeps_its_own_tint_and_opacity_wherever_it_is_asked_for():
    x, y = np.array([12.3, 40.1], np.float32), np.array([60, 80])
    u, shade = np.array([0.3, 0.9], np.float32), np.array([0.8, 0.6], np.float32)
    first = ls.leaf_tint(x, y, u, shade, SEED)
    again = ls.leaf_tint(x[::-1], y[::-1], u[::-1], shade[::-1], SEED)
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


def test_gust_is_calm_at_the_start_of_the_year_and_blows_the_same_again_a_year_later():
    assert ls.gust(0.0) == 0.0
    assert ls.gust(ls.YEAR) == pytest.approx(ls.gust(0.0))
    for second in (3.7, 5.0, 8.1, 10.2):
        assert ls.gust(second + ls.YEAR) == pytest.approx(ls.gust(second), abs=1e-5)


def test_gust_follows_the_measured_blows_and_never_goes_past_them():
    for second, dots in ls.GUST:
        assert ls.gust(second) == pytest.approx(dots, abs=1e-5)
    blown = [ls.gust(second) for second in np.linspace(0.0, ls.YEAR, 400)]
    assert min(dots for _, dots in ls.GUST) - 1e-6 <= min(blown)
    assert max(blown) <= max(dots for _, dots in ls.GUST) + 1e-6
    assert ls.gust(15.0) == 0.0  # the air is still for the rest of the year


def test_gust_blows_both_ways_through_the_year():
    blown = np.array([ls.gust(second) for second in np.linspace(0.0, ls.YEAR, 400)])
    assert blown.min() < -2.0 and blown.max() > 2.0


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


def test_sway_eases_in_from_its_top_row_and_is_full_a_span_below_it():
    dots = {"x": np.full(4, 10.0, np.float32), "y": np.array([74, 81, 88, 100])}
    moved = ls.sway(dots, np.full(4, 74.0), 4.0, 1.0, 14.0, 1.0)
    assert (moved - 10).tolist() == [0, 2, 4, 4]


def test_sway_takes_a_reach_for_each_dot():
    dots = {"x": np.full(2, 10.0, np.float32), "y": np.array([90, 90])}
    moved = ls.sway(dots, np.full(2, 80.0), 2.0, np.array([1.0, 2.0]), 10.0, 1.0)
    assert (moved - 10).tolist() == [2, 4]


def test_the_skirt_swings_as_one_so_no_row_of_it_ever_tears(curtain):
    skirt = curtain["which"] < 0
    assert (curtain["gain"][skirt] == 1.0).all()
    dots = {"x": curtain["x"][skirt], "y": curtain["y"][skirt]}
    top, gain = curtain["top"][skirt], curtain["gain"][skirt]
    for wind in (-3.5, -1.7, 1.7, 3.25):
        shift = ls.sway(dots, top, wind, gain, ls.SWAY_SPAN, 1.0) - dots["x"]
        for row in np.unique(dots["y"]):
            assert len(np.unique(shift[dots["y"] == row])) == 1


def test_the_skirt_stays_put_above_the_row_from_which_it_swings(curtain):
    skirt = (curtain["which"] < 0) & (curtain["y"] <= ls.SWAY_FROM)
    dots = {"x": curtain["x"][skirt], "y": curtain["y"][skirt]}
    moved = ls.sway(dots, curtain["top"][skirt], -3.5, curtain["gain"][skirt], ls.SWAY_SPAN, 1.0)
    assert (moved == dots["x"]).all()


def test_each_tail_takes_up_its_own_swing_gradually_below_the_skirt(strands, curtain):
    k = int(np.flatnonzero(strands.swing == strands.swing.max())[0])
    assert strands.swing[k] > 1.0 and strands.ribbon[k]
    mine = curtain["which"] == k
    near_skirt = curtain["gain"][mine & (curtain["y"] <= ls.SKIRT_ROW + 3)]
    far_below = curtain["gain"][mine & (curtain["y"] >= ls.SKIRT_ROW + 15)]
    assert near_skirt.mean() < far_below.mean()
    assert far_below.max() == pytest.approx(strands.swing[k])
    assert curtain["gain"][mine].min() >= 1.0 - 1e-6
