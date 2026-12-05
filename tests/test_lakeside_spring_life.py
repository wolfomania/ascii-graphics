"""Spring's small signatures: the flowers that open behind the green, the mist that comes off the
lake and the drips from the wet wood.

Pixel colours are deliberately not checked: the picture is still being tuned.
"""

import math

import numpy as np
import pytest

from dotscape.scenes import lakeside_spring_life as life
from dotscape.scenes.lakeside import H, W
from dotscape.scenes.lakeside_spring_ground import MELT
from dotscape.scenes.lakeside_time import LOOP

SEED = 7
RING_LIFE = 1.4  # seconds that the ripples of a landed drop last


# ---- flowers -------------------------------------------------------------------------
@pytest.fixture(scope="module")
def allowed(lakeside):
    """Where a flower may be planted: not on the trunk, not in the caption's corner."""
    return ~lakeside.trunk & ~((lakeside.YY >= 148) & (lakeside.XX <= 95))


def plant(lakeside, allowed, seed=SEED):
    grass = lakeside.grass
    return life.plant(lakeside.land, grass.melts, grass.wake, grass.sunlit, seed, allowed)


@pytest.fixture(scope="module")
def flowers(lakeside, allowed):
    return plant(lakeside, allowed)


def planted(flowers, key):
    """``key`` of the flowers themselves, the first dots, which come before those of a clump."""
    return flowers[key][: life.FLOWERS]


def cells(flowers):
    """The column and row of each flower itself, as whole numbers."""
    return planted(flowers, "x").astype(int), planted(flowers, "y").astype(int)


def test_the_meadow_has_room_for_all_the_flowers_that_are_asked_for_and_their_clumps(flowers):
    n = len(flowers["x"])
    assert len(planted(flowers, "x")) == life.FLOWERS
    assert life.FLOWERS < n <= 4 * life.FLOWERS  # a flower is one dot and up to three beside it
    assert all(len(values) == n for values in flowers.values())


def test_each_flower_is_planted_on_the_land_where_it_may_grow(lakeside, allowed, flowers):
    x, y = cells(flowers)
    assert lakeside.land[y, x].all()
    assert allowed[y, x].all()


def test_flowers_grow_only_on_the_land_given_and_never_where_it_is_kept_clear():
    land = np.zeros((40, 50), bool)
    land[10:35, 5:45] = True
    clear = np.ones(land.shape, bool)
    clear[:, 20:30] = False
    melts = np.full(land.shape, 22.0, np.float32)

    flowers = life.plant(land, melts, melts + 1.15, np.ones(land.shape, np.float32), SEED, clear)

    x, y = cells(flowers)
    assert len(x) == life.FLOWERS
    assert land[y, x].all() and clear[y, x].all()


def test_the_dots_of_a_clump_lie_beside_their_flower_and_never_on_the_lake(lakeside, flowers):
    x, y = flowers["x"], flowers["y"]
    own = set(zip(x[: life.FLOWERS].tolist(), y[: life.FLOWERS].tolist(), strict=True))
    for dx, dy in zip(x[life.FLOWERS :].tolist(), y[life.FLOWERS :].tolist(), strict=True):
        assert {(dx - 1, dy), (dx + 1, dy), (dx, dy - 1)} & own
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)  # a clump may overhang the picture a dot
    assert not lakeside.water[y[inside].astype(int), x[inside].astype(int)].any()
    assert x.min() >= -1 and x.max() <= W and y.max() <= H


def test_the_flowers_are_planted_apart_with_a_row_counting_more_than_a_column(flowers):
    x, y = planted(flowers, "x"), planted(flowers, "y")
    gap = (x[:, None] - x[None, :]) ** 2 + 1.6 * (y[:, None] - y[None, :]) ** 2
    np.fill_diagonal(gap, np.inf)
    assert gap.min() >= life.APART**2


def test_the_flowers_grow_in_the_sun_more_than_in_the_shade_of_the_tree(lakeside, allowed, flowers):
    sun = lakeside.grass.sunlit
    x, y = cells(flowers)
    assert sun[y, x].mean() > sun[lakeside.land & allowed].mean() + 0.2


def test_the_same_seed_plants_the_same_flowers_and_another_seed_others(lakeside, allowed, flowers):
    again = plant(lakeside, allowed)
    assert flowers.keys() == again.keys()
    assert all(np.array_equal(flowers[key], again[key]) for key in flowers)
    other = plant(lakeside, allowed, SEED + 1)
    assert not (
        np.array_equal(flowers["x"], other["x"]) and np.array_equal(flowers["y"], other["y"])
    )


def test_the_kinds_of_flower_open_one_after_another_in_the_order_of_their_table():
    delays = [delay for _, _, delay in life.KINDS]
    assert delays == sorted(delays)
    for share, colour, _ in life.KINDS:
        assert share > 0.0
        assert len(colour) == 3 and all(0 <= part <= 255 for part in colour)


def test_every_flower_takes_the_colour_of_one_of_the_kinds_and_more_than_one_kind_grows(flowers):
    kinds = {tuple(colour) for _, colour, _ in life.KINDS}
    grown = {tuple(c) for c in np.round(planted(flowers, "colour") * 255).astype(int).tolist()}
    assert grown <= kinds
    assert len(grown) > 1


def test_a_flower_opens_after_the_thaw_has_begun_and_closes_before_the_year_ends(flowers):
    opens, closes = flowers["opens"], flowers["closes"]
    assert (opens < closes).all()
    assert opens.min() > MELT[0] - 0.5
    assert closes.min() >= life.FADE[0] - 1e-4 and closes.max() <= life.FADE[1] + 1e-4
    assert life.FADE[1] < LOOP


def test_a_flower_opens_in_the_wake_of_the_melt_and_of_the_grass_beneath_it(lakeside, flowers):
    x, y = cells(flowers)
    soonest = min(delay for _, _, delay in life.KINDS)
    assert (planted(flowers, "opens") >= lakeside.grass.wake[y, x] + soonest - 1e-4).all()
    assert (planted(flowers, "opens") > lakeside.grass.melts[y, x] - 0.5).all()


def paint(flowers, t, wind=0.0):
    """The number of flowers open at ``t`` and the canvas of black that they were painted on."""
    canvas = np.zeros((H, W, 3), np.float32)
    return life.bloom(canvas, flowers, t, wind), canvas


def test_no_flower_is_open_before_the_first_opens_or_after_the_last_has_shut(flowers):
    for t in (20.0, flowers["opens"].min() - 0.01, LOOP - 0.05):
        count, canvas = paint(flowers, t)
        assert count == 0 and not canvas.any()


def test_the_flowers_open_in_a_rising_number_and_shut_in_a_falling_one(flowers):
    opening = [paint(flowers, t)[0] for t in np.arange(20.0, life.FADE[0], 0.25)]
    assert opening == sorted(opening) and opening[-1] > opening[0]
    shutting = [paint(flowers, t)[0] for t in np.arange(flowers["opens"].max() + 1.0, LOOP, 0.05)]
    assert shutting == sorted(shutting, reverse=True) and shutting[0] > shutting[-1] == 0


def test_a_flower_paints_only_its_own_dot_when_there_is_no_wind(flowers):
    count, canvas = paint(flowers, 24.0)
    x, y = flowers["x"], flowers["y"]
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    grown = np.zeros((H, W), bool)
    grown[y[inside].astype(int), x[inside].astype(int)] = True
    painted = canvas.any(axis=2)
    assert count > 0 and painted.any()
    assert not (painted & ~grown).any()
    assert canvas.min() >= 0.0 and canvas.max() <= 1.0


def test_a_gust_nods_some_of_the_flowers_a_dot_or_two_aside_and_leaves_the_rest(flowers):
    calm_open, calm = paint(flowers, 24.0)
    gust_open, gust = paint(flowers, 24.0, wind=1.0)
    still, nodding = calm.any(axis=2), gust.any(axis=2)
    near = still.copy()  # every dot within two of a calm flower, to either side
    for shift in (1, 2):
        near[:, shift:] |= still[:, :-shift]
        near[:, :-shift] |= still[:, shift:]
    assert calm_open == gust_open  # the same flowers are open
    assert not np.array_equal(still, nodding)  # some have moved
    assert (still & nodding).any()  # and some have not
    assert not (nodding & ~near).any()  # none has strayed more than two dots


def test_the_scene_counts_its_open_flowers_up_through_the_thaw_and_none_at_the_years_end(lakeside):
    counts = []
    for t in (21.0, 23.0, 25.0, 26.5):
        lakeside.draw(t)
        counts.append(lakeside.stats["blooms"])
    assert counts == sorted(set(counts))  # each more than the last
    lakeside.draw(LOOP - 0.05)
    assert lakeside.stats["blooms"] == 0
    lakeside.draw(18.5)
    assert "blooms" not in lakeside.stats


# ---- mist ----------------------------------------------------------------------------
def test_the_mist_level_is_0_outside_its_window_and_up_to_1_inside_it():
    seconds = np.arange(0.0, LOOP, 0.01)
    level = np.array([life.mist_level(t) for t in seconds])
    outside = (seconds <= life.MIST_RISE[0]) | (seconds >= life.MIST_FALL[1])
    assert not level[outside].any()
    assert level[~outside].min() > 0.0
    assert level.max() == pytest.approx(1.0)
    assert life.mist_level(0.0) == 0.0 == life.mist_level(LOOP - 0.01)


def test_the_mist_gathers_then_thins_and_does_not_go_back_on_itself():
    assert life.MIST_RISE[1] <= life.MIST_FALL[0]  # it has gathered before it starts to thin
    seconds = np.arange(0.0, LOOP, 0.01)
    level = np.array([life.mist_level(t) for t in seconds])
    gathering = (seconds >= life.MIST_RISE[0]) & (seconds <= life.MIST_RISE[1])
    thinning = (seconds >= life.MIST_FALL[0]) & (seconds <= life.MIST_FALL[1])
    assert (np.diff(level[gathering]) >= 0.0).all()
    assert (np.diff(level[thinning]) <= 0.0).all()
    between = (seconds >= life.MIST_RISE[1]) & (seconds <= life.MIST_FALL[0])
    assert level[between].min() == pytest.approx(1.0)


def test_the_mist_tile_is_as_tall_as_its_rows_and_wide_enough_for_its_drift():
    noise, band = life.mist_tile(W, SEED)
    rows = life.MIST_ROWS[1] - life.MIST_ROWS[0]
    drift = life.DRIFT * (life.MIST_FALL[1] - life.MIST_RISE[0])
    assert noise.shape == band.shape and noise.shape[0] == rows
    assert noise.shape[1] >= W + int(drift) + 1
    assert noise.dtype == band.dtype == np.float32
    assert noise.min() >= 0.0 and noise.max() <= 1.0
    assert band.min() >= 0.0 and band.max() <= 1.0


def lake_canvas():
    """A canvas of random colours, so that every dot differs and a stray write shows."""
    return np.random.default_rng(3).random((H, W, 3), dtype=np.float32)


@pytest.mark.parametrize("t", [0.0, life.MIST_RISE[0], life.MIST_FALL[1], LOOP - 0.01])
def test_mist_hands_back_the_same_canvas_untouched_when_its_level_is_0(t):
    canvas, before = lake_canvas(), lake_canvas()
    out = life.mist(canvas, life.mist_tile(W, SEED), t, W)
    assert out is canvas and np.array_equal(canvas, before)


@pytest.mark.parametrize("t", [21.9, 23.0, 25.0, 26.3])
def test_mist_blends_towards_its_colour_only_on_its_own_rows_and_stays_in_range(t):
    canvas, before = lake_canvas(), lake_canvas()

    out = life.mist(canvas, life.mist_tile(W, SEED), t, W)

    top, bottom = life.MIST_ROWS
    assert out is canvas and out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert np.array_equal(out[:top], before[:top]) and np.array_equal(out[bottom:], before[bottom:])
    assert np.abs(out[top:bottom] - before[top:bottom]).max() > 0.0
    now = np.abs(out - life.MIST_COLOUR).sum(axis=-1)
    assert (now <= np.abs(before - life.MIST_COLOUR).sum(axis=-1) + 1e-5).all()


def test_the_mist_lies_thickest_about_its_centre_row_and_thins_away_from_it():
    canvas, before = lake_canvas(), lake_canvas()
    life.mist(canvas, life.mist_tile(W, SEED), 23.0, W)
    change = np.abs(canvas - before).mean(axis=(1, 2))
    centre, spread = life.MIST_AT
    rows = np.arange(H)
    near = (np.abs(rows - centre) <= spread) & (rows >= life.MIST_ROWS[0])
    far = (
        (np.abs(rows - centre) > spread) & (rows >= life.MIST_ROWS[0]) & (rows < life.MIST_ROWS[1])
    )
    assert change[near].mean() > 1.5 * change[far].mean()


def test_the_mist_paints_every_frame_of_its_window_without_running_off_its_tile():
    tile = life.mist_tile(W, SEED)
    for t in np.arange(life.MIST_RISE[0] + 0.05, life.MIST_FALL[1] - 0.2, 0.1):
        canvas, before = lake_canvas(), lake_canvas()
        life.mist(canvas, tile, float(t), W)
        assert canvas.shape == (H, W, 3)
        assert not np.array_equal(canvas, before)
    last = lake_canvas()  # the drift is farthest on the last frame, with the least mist
    assert life.mist(last, tile, life.MIST_FALL[1] - 1e-3, W).shape == (H, W, 3)


# ---- drips ---------------------------------------------------------------------------
COLUMNS = {x for x, *_ in life.DRIPS}
WATER = {x: water for x, _, water, *_ in life.DRIPS}


def fall_time(top, water):
    """Seconds that a drop takes to fall from the tip of a strand to the water."""
    return math.sqrt(2 * (water - top) / life.GRAVITY)


def by_the_table(t):
    """Every drop in the air at ``t`` and every ring of ripples, worked out one drop at a time."""
    air, rings = [], []
    for x, top, water, first, gap in life.DRIPS:
        fall, n = fall_time(top, water), 0
        while first + n * gap <= life.DRIP_UNTIL:
            age = t - (first + n * gap)
            if 0 <= age < fall:
                air.append((x, top + 0.5 * life.GRAVITY * age * age))
            elif fall <= age < fall + RING_LIFE:
                rings.append((x, water, age - fall))
            n += 1
    return sorted(air), sorted(rings)


def test_the_drips_follow_the_table_drop_by_drop():
    for t in np.arange(19.9, 26.5, 0.0373):
        air, rings = life.drips(float(t))
        wanted_air, wanted_rings = by_the_table(float(t))
        assert np.allclose(
            np.array(sorted(air)).reshape(-1, 2), np.array(wanted_air).reshape(-1, 2)
        )
        assert len(rings) == len(wanted_rings)
        assert np.allclose(
            np.array(sorted(rings)).reshape(-1, 3), np.array(wanted_rings).reshape(-1, 3)
        )


def test_nothing_drips_before_the_first_drop_or_after_the_last_ring_is_gone():
    first = min(first for _, _, _, first, _ in life.DRIPS)
    last = max(
        first
        + math.floor((life.DRIP_UNTIL - first) / gap) * gap  # the last drop to leave the tip
        + fall_time(top, water)
        + RING_LIFE
        for _, top, water, first, gap in life.DRIPS
    )
    for t in (0.0, first - 0.5, first - 0.01, last + 0.01, LOOP - 0.01):
        assert life.drips(t) == ([], [])


@pytest.mark.parametrize(("x", "top", "water", "first", "gap"), life.DRIPS)
def test_a_drop_leaves_the_tip_of_its_strand_and_falls_faster_and_faster_to_the_water(
    x, top, water, first, gap
):
    fall = fall_time(top, water)
    rows = []
    for t in np.linspace(first + 0.001, first + fall - 0.001, 8):
        (row,) = [y for column, y in life.drips(float(t))[0] if column == x]
        rows.append(row)
    assert rows[0] == pytest.approx(top, abs=0.05)
    assert rows[-1] < water
    assert (np.diff(rows) > 0.0).all()  # always on the way down
    assert (np.diff(rows, n=2) > 0.0).all()  # and every step longer than the last


@pytest.mark.parametrize(("x", "top", "water", "first", "gap"), life.DRIPS)
def test_a_drop_that_lands_rings_in_the_water_row_of_its_strand_for_a_while(
    x, top, water, first, gap
):
    landed = first + fall_time(top, water)
    for since in (0.02, 0.5, RING_LIFE - 0.05):
        rings = life.drips(landed + since)[1]
        assert any(
            column == x and row == water and age == pytest.approx(since, abs=1e-6)
            for column, row, age in rings
        )


def test_every_drop_and_ring_is_at_a_column_of_the_table_and_a_ring_lies_in_its_waters_row():
    for t in np.arange(19.9, 26.5, 0.0373):
        air, rings = life.drips(float(t))
        assert {x for x, _ in air} <= COLUMNS
        assert all(y < WATER[x] for x, y in air)  # a drop in the air is still above the water
        for x, row, age in rings:
            assert x in COLUMNS and row == WATER[x]
            assert 0.0 <= age < RING_LIFE
