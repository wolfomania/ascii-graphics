"""The waves of spring: the sap that rises in the willow from the trunk, the thaw that spreads
down from the far horizon over the lake, and the melt that creeps up the meadow from the water.

Pixel colours are deliberately not checked: the picture is still being tuned.
"""

import inspect

import numpy as np
import pytest

from dotscape.scenes import lakeside_spring_ground as ground
from dotscape.scenes import lakeside_spring_horizon as horizon
from dotscape.scenes import lakeside_spring_sap as sap
from dotscape.scenes.lakeside_colour import ramp
from dotscape.scenes.lakeside_sky import FarSide
from dotscape.scenes.lakeside_time import LOOP

SEED = 7
Y, X = np.mgrid[0:162, 0:135].astype(np.float32)
FROM_TRUNK = np.hypot(X - sap.TRUNK[0], 1.5 * (Y - sap.TRUNK[1]))  # how far the sap counts it
RINGS = ((0, 30), (30, 60), (60, 90), (90, 120), (120, 400))  # bands of FROM_TRUNK
AGES = np.arange(0.0, 6.0, 0.05)  # seconds since a leaf was born
LUMA = np.array([0.299, 0.587, 0.114], np.float32)


# ---- the sap in the willow --------------------------------------------------------------
def test_the_sap_arrives_from_the_first_second_of_its_window_to_the_last():
    when = sap.sap_time(X, Y, SEED)
    assert when.dtype == np.float32 and when.shape == X.shape
    assert when.min() == pytest.approx(sap.SAP[0], abs=0.01)
    assert when.max() == pytest.approx(sap.SAP[1], abs=0.01)


def test_the_sap_comes_to_the_dots_by_the_trunk_first_and_the_far_ones_last():
    when = sap.sap_time(X, Y, SEED)
    rings = [when[(FROM_TRUNK >= low) & (FROM_TRUNK < high)].mean() for low, high in RINGS]
    assert rings == sorted(rings)
    assert rings[-1] - rings[0] > 0.6 * (sap.SAP[1] - sap.SAP[0])


def test_the_front_of_the_sap_is_ragged_not_a_clean_ring():
    when = sap.sap_time(X, Y, SEED)
    ring = (FROM_TRUNK >= 60) & (FROM_TRUNK < 62)
    assert when[ring].std() > 0.05


def test_the_sap_front_is_the_same_for_one_seed_and_another_for_another():
    assert np.array_equal(sap.sap_time(X, Y, SEED), sap.sap_time(X, Y, SEED))
    assert not np.array_equal(sap.sap_time(X, Y, SEED), sap.sap_time(X, Y, SEED + 1))


def test_a_crown_leaf_keeps_the_measured_order_as_jitter_on_the_saps_second():
    x, y = np.full(3, 60.0, np.float32), np.full(3, 20.0, np.float32)
    born = sap.crown_returns(x, y, np.array([20.0, 21.0, np.inf], np.float32), SEED)
    assert born.dtype == np.float32
    assert born[1] - born[0] == pytest.approx(sap.KEEP, abs=1e-4)  # a second later, a share of it
    assert np.isinf(born[2])  # a dot that never leafs stays so


def test_the_leaves_of_a_strand_come_out_down_it_a_little_later_each_row():
    rows = np.arange(60.0, 80.0, dtype=np.float32)  # short and near the trunk: nowhere near a cap
    at = np.full(len(rows), 100.0, np.float32)
    limb, old = np.full(len(rows), 56.0, np.float32), np.full(len(rows), 24.9, np.float32)

    born = sap.strand_returns(at, rows, limb, old, SEED)

    assert born.dtype == np.float32
    assert np.allclose(np.diff(born), sap.SLOW, atol=1e-4)


def test_no_strand_leaf_is_born_too_late_to_fade_in_before_the_ripening_ends():
    far = np.array([5.0, 5.0], np.float32)
    rows, limb = np.array([100.0, 200.0], np.float32), np.array([40.0, 40.0], np.float32)
    born = sap.strand_returns(far, rows, limb, np.array([40.0, 40.0], np.float32), SEED)
    assert (born <= sap.FINISH[1] - sap.GROW).all()


def test_the_willow_leafs_out_from_the_trunk_on_the_right_to_the_far_end_on_the_left(lakeside):
    crown, x = lakeside.crown, lakeside.XX
    near, far = crown & (x > 100), crown & (x < 30)
    assert lakeside.returns[near].mean() + 0.5 < lakeside.returns[far].mean()


def test_every_leaf_of_the_willow_is_born_in_time_to_fade_in_before_the_year_ends(lakeside):
    births = np.concatenate([lakeside.returns[lakeside.crown], lakeside.strands["returns"]])
    assert np.isfinite(births).all()
    assert births.max() <= sap.FINISH[1] - sap.GROW


def test_finish_is_0_before_its_window_and_1_after_it_and_only_ever_grows():
    seconds = np.arange(0.0, LOOP, 0.01)
    shares = np.array([sap.finish(t) for t in seconds])
    assert (shares[seconds <= sap.FINISH[0]] == 0.0).all()
    assert (shares[seconds >= sap.FINISH[1]] == 1.0).all()
    assert (np.diff(shares) >= 0.0).all()


def test_a_newborn_leaf_is_all_lime_and_bud_and_each_goes_with_age():
    lime, bud = sap.newborn(AGES, sap.FINISH[0])
    assert lime[0] == bud[0] == 1.0
    assert (np.diff(lime) <= 0.0).all() and (np.diff(bud) <= 0.0).all()
    assert (lime[AGES >= sap.LIME_SPAN] == 0.0).all()
    assert (bud[AGES >= sap.BUD_SPAN] == 0.0).all()


def test_every_leaf_has_ripened_by_the_end_of_the_finish_whatever_its_age():
    lime, bud = sap.newborn(AGES, sap.FINISH[1])
    assert not lime.any() and not bud.any()
    assert (sap.cover(AGES[AGES >= sap.GROW], sap.FINISH[1]) == 1.0).all()


@pytest.mark.parametrize("t", [24.0, 25.5, 26.5, 27.5])
def test_a_leaf_hides_nothing_when_born_and_more_with_age_until_it_hides_all(t):
    cover = sap.cover(AGES, t)
    assert cover[0] == 0.0
    assert cover.min() >= 0.0 and cover.max() <= 1.0
    assert (np.diff(cover) >= 0.0).all()
    assert cover[AGES >= sap.GROW + sap.RIPE] == pytest.approx(1.0)


def test_a_leaf_that_has_just_faded_in_still_lets_the_background_through_while_it_is_young():
    assert 0.0 < sap.cover(sap.GROW, sap.FINISH[0]) < 1.0


def test_a_leaf_fades_in_from_nothing_to_all_of_itself_and_never_back():
    fade = sap.grow(np.arange(-1.0, 3.0, 0.05))
    assert fade.min() == 0.0 and fade.max() == 1.0
    assert (np.diff(fade) >= 0.0).all()
    assert sap.grow(sap.GROW) == 1.0


def test_a_leaf_ripens_into_its_own_colour_and_is_that_colour_in_the_end():
    colour = np.random.default_rng(1).random((len(AGES), 3)).astype(np.float32)
    bud = np.array([0.2, 0.25, 0.25], np.float32)

    young, hides = sap.ripen(colour, bud, AGES, sap.FINISH[0])
    last, _ = sap.ripen(colour, bud, AGES, sap.FINISH[1])

    ripe = AGES >= sap.LIME_SPAN
    assert np.allclose(young[ripe], colour[ripe])
    assert np.abs(young[~ripe] - colour[~ripe]).max() > 0.01  # while young it leans away from it
    assert np.allclose(hides, sap.cover(AGES, sap.FINISH[0]))
    assert np.allclose(last, colour)


def test_the_sap_colours_a_bare_strand_lighter_where_it_is_lit_with_a_few_catkins():
    tone = np.linspace(0.0, 1.0, 400, dtype=np.float32)
    colour = sap.frond_sap(tone, np.arange(400, dtype=np.float32), np.full(400, 40.0), SEED)
    catkin = np.isclose(colour, np.asarray(sap.CATKIN, np.float32) / 255).all(axis=1)

    assert colour.shape == (400, 3) and colour.dtype == np.float32
    assert colour.min() >= 0.0 and colour.max() <= 1.0
    assert 0.0 < catkin.mean() < 0.3
    lit = np.corrcoef(tone[~catkin], (colour @ LUMA)[~catkin])[0, 1]
    assert lit > 0.9  # the other dots, lit more, are lighter


def test_a_bare_strand_takes_the_sap_before_its_leaves_and_is_gone_after_them():
    plain, ahead = np.full((3, 3), 0.25, np.float32), np.full((3, 3), 0.6, np.float32)
    when = np.array([24.0, 25.0, 26.0], np.float32)
    seconds = np.arange(20.0, 28.0, 0.1)

    shown = [sap.frond_colour(plain, ahead, when, t) for t in seconds]

    colour = np.array([c[:, 0] for c, _ in shown])  # one dot's red, down the seconds
    opacity = np.array([a for _, a in shown])
    assert np.allclose(colour[0], 0.25) and np.allclose(colour[-1], 0.6)
    assert (np.diff(colour, axis=0) >= -1e-6).all()  # plain to sap, never back
    assert opacity.min() >= 0.0 and opacity.max() <= 1.0
    assert (opacity[0] > 0.5).all() and not opacity[-1].any()
    assert (np.diff(opacity, axis=0) <= 1e-6).all()  # more and more gone
    for k, born in enumerate(when):
        at_birth = int(np.argmin(np.abs(seconds - born)))
        assert np.allclose(colour[seconds < born - sap.SAP_LEAD, k], 0.25)  # plain until the lead
        assert (colour[at_birth, k] - 0.25) / (0.6 - 0.25) > 0.5  # mostly sap as the leaf is born
        assert opacity[at_birth, k] > 0.5  # and the strand still shows then


# ---- the thaw on the far side and the lake ----------------------------------------------
ROWS, WIDTH = 86, 135


def test_far_when_gives_each_dot_above_the_water_a_float32_second():
    when = horizon.far_when(ROWS, WIDTH, SEED)
    assert when.shape == (ROWS, WIDTH) and when.dtype == np.float32
    margin = 2 * horizon.RAGGED  # the front strays from a straight line by about as much
    assert when.min() > horizon.FAR[0] - margin and when.max() < horizon.FAR[1] + margin


def test_the_thaw_reaches_the_horizon_first_and_the_top_of_the_sky_last():
    ridge = inspect.signature(horizon.far_when).parameters["ridge"].default
    rows = horizon.far_when(ROWS, WIDTH, SEED).mean(axis=1)  # the mean second of each row
    assert rows[-1] == pytest.approx(horizon.FAR[0], abs=horizon.RAGGED)
    assert rows[: int(ridge) - 3].mean() == pytest.approx(horizon.FAR[1], abs=horizon.RAGGED)
    bands = [rows[low:high].mean() for low, high in ((34, 46), (50, 60), (65, 75), (78, 86))]
    assert bands == sorted(bands, reverse=True)  # later the further up


def test_the_far_wave_waits_for_the_top_of_the_sky_only_above_the_ridge():
    low = horizon.far_when(ROWS, WIDTH, SEED, ridge=20.0).mean(axis=1)
    high = horizon.far_when(ROWS, WIDTH, SEED, ridge=45.0).mean(axis=1)
    assert low[:17].mean() == pytest.approx(horizon.FAR[1], abs=horizon.RAGGED)
    assert high[:42].mean() == pytest.approx(horizon.FAR[1], abs=horizon.RAGGED)
    assert low[20:].mean() < high[20:].mean()  # the higher the ridge, the more rows wait for last


def test_the_far_wave_is_the_same_for_one_seed_and_another_for_another():
    again = horizon.far_when(ROWS, WIDTH, SEED)
    assert np.array_equal(again, horizon.far_when(ROWS, WIDTH, SEED))
    assert not np.array_equal(again, horizon.far_when(ROWS, WIDTH, SEED + 1))


def test_lake_when_gives_each_dot_of_the_lake_a_float32_second():
    when = horizon.lake_when(34, WIDTH, SEED)
    assert when.shape == (34, WIDTH) and when.dtype == np.float32
    margin = 2 * horizon.RAGGED
    assert when.min() > horizon.LAKE[0] - margin and when.max() < horizon.LAKE[1] + margin


def test_the_thaw_reaches_the_far_shore_of_the_lake_first_and_the_near_shore_last():
    rows = horizon.lake_when(34, WIDTH, SEED).mean(axis=1)
    assert rows[0] == pytest.approx(horizon.LAKE[0], abs=horizon.RAGGED)
    assert rows[-1] == pytest.approx(horizon.LAKE[1], abs=horizon.RAGGED)
    assert (np.diff(rows[::8]) > 0.0).all()  # later every few rows down


def test_the_lake_wave_is_the_same_for_one_seed_and_another_for_another():
    again = horizon.lake_when(34, WIDTH, SEED)
    assert np.array_equal(again, horizon.lake_when(34, WIDTH, SEED))
    assert not np.array_equal(again, horizon.lake_when(34, WIDTH, SEED + 1))


def test_the_thaw_spreads_from_the_horizon_to_the_lake_and_is_over_before_the_year_is():
    assert horizon.FAR[0] <= horizon.LAKE[0] < horizon.LAKE[1]  # the lake turns after the horizon
    far = horizon.far_when(ROWS, WIDTH, SEED)
    lake = horizon.lake_when(34, WIDTH, SEED)
    assert far.max() + horizon.WIDTH < LOOP
    assert lake.max() + horizon.LAKE_WIDTH < LOOP


def test_no_dot_of_the_far_side_has_turned_when_its_wave_opens_and_all_have_when_it_closes():
    far = FarSide(ROWS, WIDTH)
    inside = [t for t in np.arange(19.0, LOOP, 0.01) if far.wave(float(t)) is not None]
    assert (far.wave(float(inside[0])) == 0.0).all()
    assert (far.wave(float(inside[-1])) == 1.0).all()


# ---- the melt on the meadow ---------------------------------------------------------------
@pytest.fixture(scope="module")
def grass(lakeside):
    return lakeside.grass


@pytest.fixture(scope="module")
def fields(grass):
    return ground.thaw_fields(grass)


def rows_below_the_shore(grass):
    """For each dot, how many rows it lies below the shore line of its column."""
    return grass.y - grass.shore[None, :]


def test_thaw_fields_give_each_dot_a_float32_second_to_melt_and_another_to_wake(grass, fields):
    melts, wake = fields
    assert melts.dtype == wake.dtype == np.float32
    assert melts.shape == wake.shape == grass.land.shape


def test_the_grass_keeps_the_fields_of_the_thaw_as_its_own(grass, fields):
    assert np.array_equal(grass.melts, fields[0]) and np.array_equal(grass.wake, fields[1])


def test_the_meadow_is_half_melted_from_the_first_second_of_the_thaw_to_the_last(grass, fields):
    melts = fields[0][grass.land]
    first, last = ground.MELT
    assert melts.min() == pytest.approx(first, abs=1e-3)
    assert melts.max() == pytest.approx(last, abs=1e-3)


def test_the_tufts_on_the_bank_by_the_water_go_before_any_of_the_meadow(grass, fields):
    bank = grass.ground & ~grass.land
    assert bank.any()
    assert (fields[0][bank] <= ground.MELT[0] + 1e-6).all()


def test_the_snow_goes_first_by_the_water_and_later_the_further_it_lies_from_it(grass, fields):
    depth = rows_below_the_shore(grass)
    bands = ((0, 6), (6, 14), (14, 24), (24, 34))
    means = [fields[0][grass.land & (depth >= low) & (depth < high)].mean() for low, high in bands]
    assert means == sorted(means)
    assert means[-1] - means[0] > 0.2 * (ground.MELT[1] - ground.MELT[0])


def test_the_snow_goes_first_in_the_sun_and_last_in_the_shade_of_the_tree(grass, fields):
    melts = fields[0]
    sunny, shady = grass.land & (grass.sunlit > 0.9), grass.land & (grass.sunlit < 0.1)
    assert sunny.any() and shady.any()
    assert melts[sunny].mean() + 0.2 * (ground.MELT[1] - ground.MELT[0]) < melts[shady].mean()


def test_the_front_of_the_melt_is_ragged_so_that_neighbours_melt_at_their_own_moments(
    grass, fields
):
    melts, land = fields[0], grass.land
    beside = land[:, 1:] & land[:, :-1]
    assert np.abs(np.diff(melts, axis=1))[beside].mean() > 0.05


@pytest.mark.parametrize("t", [22.0, 23.0])
def test_the_snow_on_a_dot_is_half_melted_at_the_second_that_the_thaw_gives_it(grass, t):
    here = grass.land & (np.abs(grass.melts - t) < 0.01)
    assert here.sum() > 5
    assert grass.snow_cover(t)[here] == pytest.approx(0.5, abs=0.03)


def test_the_grass_wakes_after_the_snow_leaves_it_by_about_the_delay(grass, fields):
    melts, wake = fields
    later = (wake - melts)[grass.land]
    assert (later > 0.0).all()
    assert later.mean() == pytest.approx(ground.WAKE_DELAY, abs=0.1)
    assert np.corrcoef(melts[grass.land], wake[grass.land])[0, 1] > 0.9


LIGHT = np.linspace(0.0, 1.0, 11, dtype=np.float32)
GREEN = np.tile(np.array([0.2, 0.6, 0.25], np.float32), (len(LIGHT), 1))
WAKES = np.full(len(LIGHT), 20.0, np.float32)


def test_a_dot_is_dormant_straw_until_its_grass_wakes():
    long_before = 20.0 - ground.WAKE_SPAN - ground.FRESH_SPAN
    colour = ground.spring_colour(GREEN, LIGHT, WAKES, long_before)
    assert np.allclose(colour, ramp(ground.DORMANT, LIGHT), atol=1e-6)


def test_a_dot_is_the_given_green_once_it_has_woken_and_its_flush_has_gone():
    long_after = 20.0 + 1.5 * ground.WAKE_SPAN + ground.FRESH_SPAN
    assert np.allclose(ground.spring_colour(GREEN, LIGHT, WAKES, long_after), GREEN, atol=1e-6)


def test_a_dot_is_half_way_from_straw_to_green_with_a_fresh_flush_when_its_grass_wakes():
    straw = ramp(ground.DORMANT, LIGHT)
    colour = ground.spring_colour(GREEN, LIGHT, WAKES, 20.0)
    assert np.allclose(colour, (straw + GREEN) / 2 + ground.FRESH_TINT, atol=1e-6)


def test_spring_colour_keeps_the_shape_of_the_meadow_it_is_given_in_float32():
    light = np.full((4, 6), 0.5, np.float32)
    colour = ground.spring_colour(np.full((4, 6, 3), 0.4, np.float32), light, light + 20.0, 20.5)
    assert colour.shape == (4, 6, 3) and colour.dtype == np.float32


def wetness_at(age):
    """How wet a dot of land is ``age`` seconds after its snow is half melted."""
    melts, land = np.full((2, 3), 22.0, np.float32), np.ones((2, 3), bool)
    return float(ground.wetness(melts, land, 22.0 + age)[0, 0])


def test_the_ground_is_dry_then_wetter_as_the_snow_thins_then_dries_again():
    ages = np.arange(-5.0, ground.WET_SPAN + 3.0, 0.05)
    wet = np.array([wetness_at(age) for age in ages])
    peak = int(np.argmax(wet))
    assert wet[0] == 0.0 and wet[-1] == 0.0  # dry before the snow thins and long after it
    assert wetness_at(ground.WET_SPAN + 0.01) == 0.0  # dark for WET_SPAN seconds, no longer
    assert 0.9 < wet[peak] <= 1.0
    assert abs(ages[peak]) < ground.WET_SPAN / 2  # wettest about when the snow is half gone
    assert (np.diff(wet[: peak + 1]) >= -1e-9).all()  # wetter as the snow thins
    assert (np.diff(wet[peak:]) <= 1e-9).all()  # then drier


def test_the_meadow_is_wet_from_0_to_1_only_on_the_land_and_only_while_the_thaw_lasts(grass):
    land, melts = grass.land, grass.melts
    for t in np.arange(20.0, LOOP, 0.25):
        wet = ground.wetness(melts, land, t)
        assert wet.min() >= 0.0 and wet.max() <= 1.0
        assert not wet[~land].any()
    assert not ground.wetness(melts, land, ground.MELT[0] - 3.0).any()
    assert not ground.wetness(melts, land, ground.MELT[1] + ground.WET_SPAN + 0.01).any()
    assert ground.wetness(melts, land, sum(ground.MELT) / 2).any()
