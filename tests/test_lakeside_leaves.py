"""The helpers that shape the willow's crown of leaves: noise, holes, leaf fall and colours."""

import numpy as np
import pytest

from dotscape.draw import box_blur
from dotscape.scenes.lakeside import WANDER
from dotscape.scenes.lakeside_leaves import (
    WITHER,
    crown_mask,
    fall_order,
    flutter,
    flutter_rhythm,
    layered,
    sky_holes,
    soften,
    wander,
    wander_levels,
    withered,
    zscore,
)
from dotscape.scenes.lakeside_time import LEGACY, LOOP

Y, X = np.mgrid[0:48, 0:72].astype(np.float32)
EVERYWHERE = np.ones(X.shape, bool)
FRESH = ((39, 19, 9), (80, 31, 14), (123, 48, 20), (173, 69, 25), (224, 106, 43), (255, 199, 106))


def neighbour_gap(field, axis):
    """Mean absolute difference between neighbouring dots along one axis."""
    return float(np.abs(np.diff(field, axis=axis)).mean())


def correlation(field, lag, axis=1):
    """Correlation of the field with itself ``lag`` dots away along one axis."""
    a, b = (field[:, lag:], field[:, :-lag]) if axis == 1 else (field[lag:], field[:-lag])
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


# ---- layered noise ----------------------------------------------------------------
def test_layered_stays_in_the_unit_range_as_float32():
    field = layered(X, Y, 3, 5.0)
    assert field.dtype == np.float32
    assert field.min() >= 0.0 and field.max() < 1.0


def test_layered_repeats_for_one_seed_and_changes_with_another():
    assert np.array_equal(layered(X, Y, 3, 5.0), layered(X, Y, 3, 5.0))
    assert not np.array_equal(layered(X, Y, 3, 5.0), layered(X, Y, 4, 5.0))


def test_layered_is_smoother_when_its_widest_octave_is_wider():
    assert neighbour_gap(layered(X, Y, 3, 12.0, count=1), 1) < neighbour_gap(
        layered(X, Y, 3, 3.0, count=1), 1
    )


def test_layered_squash_makes_features_wider_than_tall():
    field = layered(X, Y, 3, 8.0, squash=3.0, count=1)
    assert neighbour_gap(field, 0) > 2 * neighbour_gap(field, 1)


def test_layered_gain_weights_the_finer_octaves():
    coarse = layered(X, Y, 3, 8.0, gain=0.2, count=3)
    fine = layered(X, Y, 3, 8.0, gain=1.0, count=3)
    assert neighbour_gap(fine, 1) > neighbour_gap(coarse, 1)


# ---- z-scores ---------------------------------------------------------------------
def test_zscore_centres_and_scales_the_dots_inside_the_mask():
    mask = X < 40
    scored = zscore(layered(X, Y, 1, 6.0) * 7.0 + 3.0, mask)
    assert scored.dtype == np.float32
    assert scored[mask].mean() == pytest.approx(0.0, abs=1e-4)
    assert scored[mask].std() == pytest.approx(1.0, abs=1e-4)


# ---- autumn colours ---------------------------------------------------------------
def test_withered_is_the_fresh_ramp_with_every_leaf_on():
    assert np.allclose(withered(FRESH, 1.0), FRESH)


def test_withered_is_each_measured_ramp_at_its_own_share_of_leaves():
    for share, stops in WITHER:
        assert np.allclose(withered(FRESH, share), stops)


def test_withered_stays_on_the_last_ramp_when_the_tree_is_nearly_bare():
    assert np.allclose(withered(FRESH, 0.0), WITHER[0][1])


def test_withered_blends_between_two_ramps():
    (low, lower), (high, upper) = WITHER[-2:]
    between = withered(FRESH, (low + high) / 2)
    assert np.allclose(between, (np.asarray(lower, np.float32) + np.asarray(upper, np.float32)) / 2)
    nearly_full = withered(FRESH, (high + 1.0) / 2)
    assert np.allclose(
        nearly_full, (np.asarray(upper, np.float32) + np.asarray(FRESH, np.float32)) / 2
    )


def test_withered_ramps_fade_from_orange_to_grey_as_the_leaves_go():
    saturation = [np.ptp(np.asarray(stops, np.float32)[4]) for _, stops in WITHER]
    assert saturation == sorted(saturation)  # fewer leaves left, less colour in the bright stops


# ---- sky holes --------------------------------------------------------------------
HOLE = ((36.0, 24.0, 10.0, 7.0, 1.0),)


def test_sky_holes_are_open_inside_closed_outside_and_in_range():
    opening = sky_holes(X, Y, HOLE, 2)
    assert opening.dtype == np.float32
    assert opening.min() >= 0.0 and opening.max() <= 1.0
    assert opening[24, 36] == 1.0  # the middle of the hole
    assert opening[0, 0] == 0.0 and opening[47, 71] == 0.0  # well away from it


def test_sky_holes_have_ragged_rims_not_perfect_ellipses():
    opening = sky_holes(X, Y, HOLE, 2)
    ellipse = np.hypot((X - 36.0) / 10.0, (Y - 24.0) / 7.0) < 1.0
    open_dots = opening >= 0.5
    overlap = (open_dots & ellipse).sum() / (open_dots | ellipse).sum()
    assert 0.7 < overlap < 0.99  # the same hole, but not the same outline


def test_sky_holes_rims_are_soft_over_a_few_dots():
    opening = sky_holes(X, Y, HOLE, 2)
    rim = opening[24]  # along the middle row
    assert ((rim > 0.05) & (rim < 0.95)).sum() >= 4  # some dots are only partly open


def test_sky_holes_openness_caps_how_open_a_hole_gets():
    sparse = sky_holes(X, Y, ((36.0, 24.0, 10.0, 7.0, 0.4),), 2)
    assert sparse.max() == pytest.approx(0.4, abs=1e-6)


def test_sky_holes_of_two_gaps_take_the_more_open_one():
    both = sky_holes(X, Y, ((20.0, 24.0, 6.0, 6.0, 1.0), (52.0, 24.0, 6.0, 6.0, 0.5)), 2)
    assert both[24, 20] == 1.0 and both[24, 52] == pytest.approx(0.5)


def test_sky_holes_repeat_for_one_seed():
    assert np.array_equal(sky_holes(X, Y, HOLE, 2), sky_holes(X, Y, HOLE, 2))


# ---- which dots hold leaves -------------------------------------------------------
EDGE = np.full((1, X.shape[1]), 30.0, np.float32)
CLOSED = np.zeros(X.shape, np.float32)


def test_crown_mask_keeps_leaves_above_the_edge_and_clears_them_below():
    leafy = crown_mask(X, Y, EDGE, CLOSED, 4)
    assert leafy.dtype == bool
    assert leafy[:20].all()  # well above the edge
    assert not leafy[40:].any()  # well below it


def test_crown_mask_edge_breaks_into_strands_of_different_lengths():
    per_column = crown_mask(X, Y, EDGE, CLOSED, 4).sum(axis=0)
    assert per_column.max() - per_column.min() >= 3


def test_crown_mask_keeps_leaves_wherever_the_sky_is_only_partly_open():
    # Arrange: open sky on the left, half open on the right
    open_sky = np.where(X < 36, 1.0, 0.5).astype(np.float32)

    # Act
    leafy = crown_mask(X, Y, EDGE, open_sky, 4)

    # Assert: the half-open leaves stay, to be drawn half see-through
    assert not leafy[:20, :36].any()
    assert leafy[:20, 36:].all()


def test_crown_mask_repeats_for_one_seed_and_changes_with_another():
    a = crown_mask(X, Y, EDGE, CLOSED + 0.4, 4)
    assert np.array_equal(a, crown_mask(X, Y, EDGE, CLOSED + 0.4, 4))
    assert not np.array_equal(a, crown_mask(X, Y, EDGE, CLOSED + 0.4, 5))


# ---- the order in which leaves fall -----------------------------------------------
@pytest.fixture(scope="module")
def order():
    mask = (X > 6) & (Y < 36)
    return fall_order(X, Y, mask, 8), mask


def test_fall_order_spreads_the_crown_evenly_over_the_unit_range(order):
    values, mask = order
    inside = np.sort(values[mask])
    assert inside[0] == 0.0 and inside[-1] == pytest.approx(1.0)
    assert np.allclose(np.diff(inside), 1.0 / (len(inside) - 1), atol=1e-4)


@pytest.mark.parametrize("foliage", [0.1, 0.5, 0.9])
def test_the_share_of_dots_in_leaf_follows_the_foliage(order, foliage):
    values, mask = order
    assert (values[mask] < foliage).mean() == pytest.approx(foliage, abs=0.01)


def test_fall_order_goes_clump_by_clump_when_clumpy():
    lumpy = fall_order(X, Y, EVERYWHERE, 8, clumpy=2.0)
    random = fall_order(X, Y, EVERYWHERE, 8, clumpy=0.0)
    assert correlation(lumpy, 4) > correlation(random, 4) + 0.2
    assert abs(correlation(random, 1)) < 0.1


def test_fall_order_thins_a_patch_out_unevenly_before_the_tree_is_bare():
    values = fall_order(X, Y, EVERYWHERE, 8)
    half = values < 0.5
    cells = half[:48, :72].reshape(6, 8, 6, 12).mean(axis=(1, 3))  # share in leaf per patch
    assert cells.std() > 0.05  # patches differ; with pure luck they would hardly differ at all


# ---- leaves turning in the wind ---------------------------------------------------
SECONDS = np.arange(0.0, LOOP, 0.1)  # a frame every tenth of a second of the 28 s year
YEAR = SECONDS / LEGACY  # the same frames in old 21 s years, which is what ``wander`` counts in


@pytest.fixture(scope="module")
def rhythm():
    return flutter_rhythm(X, Y, 6)


def test_flutter_rhythm_gives_whole_turns_a_phase_and_a_signed_size(rhythm):
    turns, phase, size, short = rhythm
    assert rhythm.dtype == np.float32
    assert np.array_equal(turns, np.round(turns)) and turns.min() >= 8 and turns.max() <= 16
    assert phase.min() >= 0.0 and phase.max() < 2 * np.pi
    assert size.min() >= -1.0 and size.max() <= 1.0
    year = turns * LOOP / LEGACY + short  # the turns in the 28 s year, with those it lacks
    assert np.abs(short).max() <= 0.5 + 1e-6
    assert np.allclose(year, np.round(year), atol=1e-4)  # whole: the loop closes


def test_flutter_sizes_are_mostly_small_and_now_and_then_large(rhythm):
    size = np.abs(rhythm[2])
    assert np.median(size) < 0.3
    assert (size > 0.8).mean() > 0.05


def test_flutter_turns_half_the_leaves_toward_the_light_and_half_away(rhythm):
    assert (rhythm[2] > 0).mean() == pytest.approx(0.5, abs=0.05)


def test_flutter_is_still_most_of_the_time_and_brief_now_and_then(rhythm):
    # Act
    moving = np.stack([flutter(rhythm, second) != 0 for second in SECONDS])

    # Assert: a sine stays above 0.85 for 18 % of each turn
    assert moving.mean() == pytest.approx(0.18, abs=0.03)


def test_flutter_never_goes_further_than_a_leafs_own_size(rhythm):
    turned = np.stack([flutter(rhythm, second) for second in SECONDS])
    assert (np.abs(turned) <= np.abs(rhythm[2]) + 1e-6).all()


def test_flutter_comes_round_to_the_same_place_each_year(rhythm):
    # the very end of the loop, before the clock wraps, joins up with its start
    assert np.allclose(flutter(rhythm, 0.0), flutter(rhythm, LOOP - 1e-6), atol=1e-4)


@pytest.mark.parametrize("second", [0.0, 7.3, 12.34, 18.9, 19.0])
def test_flutter_keeps_the_pace_of_the_old_21_second_year_until_the_thaw(rhythm, second):
    turns, phase, size, _ = rhythm
    rise = np.sin(2 * np.pi * turns * (second / LEGACY) + phase)
    old = size * np.clip((rise - 0.85) / (1.0 - 0.85), 0.0, 1.0)
    assert np.allclose(flutter(rhythm, second), old, atol=1e-6)


def test_a_rarer_flutter_moves_fewer_leaves(rhythm):
    common = np.mean([(flutter(rhythm, second, rare=0.5) != 0).mean() for second in SECONDS])
    rare = np.mean([(flutter(rhythm, second, rare=0.95) != 0).mean() for second in SECONDS])
    assert rare < common / 2


# ---- leaves wandering slowly in the light --------------------------------------------
@pytest.fixture(scope="module")
def levels():
    return wander_levels(X, Y, 9, WANDER)


def test_wander_levels_give_each_leaf_a_level_at_each_moment_and_its_own_lag(levels):
    steps, lag = levels
    assert steps.dtype == np.float32 and lag.dtype == np.float32
    assert steps.shape == (WANDER, *X.shape) and lag.shape == X.shape
    assert steps.min() >= -1.0 and steps.max() <= 1.0
    assert lag.min() >= 0.0 and lag.max() < 1.0


def test_wander_comes_round_to_the_same_place_each_year(levels):
    # ``wander`` counts in old 21 s years, so the 28 s year is a third longer than one of them
    assert np.allclose(wander(*levels, 0.0), wander(*levels, LOOP / LEGACY), atol=1e-4)


def test_the_moments_of_the_old_year_keep_their_levels_and_lags():
    old = wander_levels(X, Y, 9, 18)
    new = wander_levels(X, Y, 9, WANDER)
    assert np.array_equal(new[0][:18], old[0])
    assert np.array_equal(new[1], old[1])
    assert not np.array_equal(new[0][18], new[0][0])  # and the moments added are new ones


def test_wander_stays_between_the_levels_it_eases_through(levels):
    moved = np.stack([wander(*levels, year) for year in YEAR])
    assert moved.dtype == np.float32
    assert np.abs(moved).max() <= 1.0


def test_a_leaf_holds_its_light_a_while_and_then_shifts(levels):
    # Arrange: a frame, the next one and one three seconds later (a step is a second)
    now = wander(*levels, 0.3)
    soon = wander(*levels, 0.3 + 0.1 / 21)
    later = wander(*levels, 0.3 + 3.0 / 21)

    # Assert
    assert np.corrcoef(now.ravel(), soon.ravel())[0, 1] > 0.9
    assert abs(np.corrcoef(now.ravel(), later.ravel())[0, 1]) < 0.1


def test_the_leaves_shift_at_their_own_moments_never_all_at_once(levels):
    # Act: how far the leaves move, on average, from each frame to the next
    moved = np.stack([wander(*levels, year) for year in YEAR])
    pace = np.abs(np.diff(moved, axis=0)).mean(axis=(1, 2))

    # Assert: in step, they would all rest together at each of their moments
    assert pace.min() > 0.8 * pace.max()


def test_soften_keeps_the_light_of_each_patch_and_cuts_its_detail():
    # Arrange
    field = layered(X, Y, 4, 3.0, gain=0.9)
    smooth = box_blur(field, 3)

    # Act
    softer = soften(field, 0.8)

    # Assert: what the blur takes away is cut to 0.8 of it, and the rest stays
    assert softer.dtype == np.float32
    assert np.allclose(softer - smooth, 0.8 * (field - smooth), atol=1e-5)
