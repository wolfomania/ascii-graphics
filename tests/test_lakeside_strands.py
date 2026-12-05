"""The willow's strands: how they are laid out, lit, swayed, emptied and filled again.

These are the pure helpers behind the lakeside scene; the scene itself is tested elsewhere.
"""

import string

import numpy as np
import pytest

from dotscape.scenes import lakeside_strand_maps as maps
from dotscape.scenes import lakeside_strands as ls
from dotscape.scenes.lakeside_spring_sap import FINISH, LIME, newborn
from dotscape.scenes.lakeside_spring_score import unwarp, warp
from dotscape.scenes.lakeside_time import LEGACY

W = 135
CROWN_ROW = 40.0
LIMB_ROW = 50.0
SEED = 7
LEAVES = 4000  # how many leaves the tint tests ask about
LETTERS = string.digits + string.ascii_lowercase + string.ascii_uppercase  # base 62: 0 to 61
STRAND_MAPS = (maps.STRANDS_WILT, maps.STRANDS_FALL, maps.STRANDS_RETURN)
BEFORE_WITHER = 5.0  # a second at which every leaf is still on and none has begun to wither
TOL = 1e-4  # how far, in seconds, a moment may stray from its bounds by rounding alone
THAW = 19.0  # the second before which the year is exactly the old one
# the phases of a leaf that is turned furthest at second 0, and of one that is between turns then
PEAK, REST = np.pi / 2.0, -np.pi / 2.0
# two maps for the moment tests, which count their letters from second ORIGIN: every dot of row r
# says the letter r (from row 61 on, Z) and every dot of column c says the letter c, so a moment
# shows which row or column was read
ORIGIN = 11.0
ROW_LETTERS = tuple(LETTERS[min(r, 61)] * 3 for r in range(69))
COLUMN_LETTERS = (LETTERS[:20],) * 69


def grow():
    """`grow_strands` under a flat crown and a flat low limb."""
    crown = np.full(W, CROWN_ROW, np.float32)
    lower = np.full(W, LIMB_ROW, np.float32)
    return ls.grow_strands(SEED, crown, lower)


@pytest.fixture(scope="module")
def strands():
    crown = np.full(W, CROWN_ROW, np.float32)
    lower = np.full(W, LIMB_ROW, np.float32)
    return ls.all_strands(SEED, crown, lower)


@pytest.fixture(scope="module")
def grown():
    return grow()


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


@pytest.fixture(scope="module")
def skirt_ends(strands):
    """The row at which the skirt ends in the column of each leaf of the curtain."""
    return ls.curtain_dots(strands, np.full(W, CROWN_ROW, np.float32), SEED)[3]


@pytest.fixture(scope="module")
def grown_tail(grown, curtain):
    """Which of the grown leaves are the tails': the curtain's come first, then the cluster's."""
    dots, n = grown[0], len(curtain["y"])
    assert np.array_equal(dots["x"][:n], curtain["x"])
    assert np.array_equal(dots["y"][:n], curtain["y"])
    tail = np.zeros(len(dots["x"]), bool)
    tail[:n] = curtain["tail"]
    return tail


def widths(strands, k):
    """How many columns wide ribbon `k` is at each of its rows, from its top to its tip."""
    rows = np.arange(np.ceil(strands.top[k]), np.floor(strands.tip[k]) + 1).astype(int)
    left, right = ls.ribbon_spans(strands, np.full(len(rows), k), rows, SEED)
    return right - left + 1


def anchors_of(strands):
    """The strands that the tails below the skirt hang from."""
    return np.flatnonzero(strands.tail)


def cores_of(strands):
    """The ribbons that show through the skirt."""
    return np.flatnonzero(strands.ribbon)


def mapped_leaves():
    """The leaves of the measured tails, read from the maps: (row, column) -> (shade, cover)."""
    leaves = {}
    rows = zip(maps.TAIL_MAP, maps.TAIL_COVER, strict=True)
    for r, (shade_row, cover_row) in enumerate(rows):
        for c, (shade, cover) in enumerate(zip(shade_row, cover_row, strict=True)):
            if shade != ".":
                leaves[maps.TAIL_MAP_ROW + r, c] = (int(shade) / 9.0, int(cover) / 9.0)
    return leaves


def test_every_strand_hangs_downwards_and_all_arrays_have_one_entry_per_strand(strands):
    n = len(strands.x0)
    assert all(len(a) == n for a in strands)
    assert (strands.tip > strands.top).all()


def test_the_stalks_carry_no_leaves_the_cores_are_ribbons_and_each_tail_has_an_anchor(strands):
    stalks = len(ls.STALKS)
    cores = slice(stalks, stalks + len(ls.CORES))
    anchors = slice(cores.stop, cores.stop + len(ls.TAILS))
    assert strands.ribbon.sum() == len(ls.CORES) and strands.ribbon[cores].all()
    assert strands.tail.sum() == len(ls.TAILS) and strands.tail[anchors].all()
    assert not strands.leafy[:stalks].any()
    assert strands.bare[:stalks].all()
    assert not strands.bare[strands.ribbon].any()  # the curtain is only leaves
    assert strands.leafy[strands.ribbon].all()


def test_each_tail_anchor_sits_at_its_column_with_its_swing_and_carries_no_leaves_itself(strands):
    anchors = anchors_of(strands)
    columns, swings = np.array(ls.TAILS, np.float32).T
    assert np.array_equal(strands.x0[anchors], columns)
    assert np.array_equal(strands.x1[anchors], columns)  # straight down
    assert np.array_equal(strands.swing[anchors], swings)
    assert not strands.ribbon[anchors].any()
    assert not strands.leafy[anchors].any()
    assert not strands.bare[anchors].any()  # nor does it show once the leaves are gone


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
    cores, anchors = cores_of(strands), anchors_of(strands)
    assert len(cores) == len(ls.CORES) and len(anchors) == len(ls.TAILS)
    assert (strands.top[cores] < ls.SKIRT_ROW).all()
    assert (strands.tip[cores] == ls.SKIRT_ROW).all()
    assert (strands.top[anchors] == ls.SKIRT_ROW + 1).all()


def test_rows_of_lists_each_row_of_a_strand_once_from_the_first_row_down(strands):
    which, row = ls.rows_of(strands, strands.top)
    for k in (0, 5, 20):
        rows = row[which == k]
        assert rows[0] == np.ceil(strands.top[k])
        assert rows[-1] == np.floor(strands.tip[k])
        assert (np.diff(rows) == 1).all()


def test_along_runs_from_nought_at_the_top_of_a_strand_to_one_at_its_tip(strands):
    k = cores_of(strands)[2]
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


def test_each_core_is_solid_through_the_skirt_and_only_the_cores_make_ribbons(strands):
    which, _, _ = ls.ribbon_cells(strands, SEED)
    cores = cores_of(strands)
    assert set(np.unique(which).tolist()) == set(cores.tolist())  # the tail anchors have none
    for k in cores:
        assert np.count_nonzero(which == k) == widths(strands, k).sum()


def test_the_tails_end_at_varied_rows_and_the_longest_reach_the_foot_of_the_curtain(curtain):
    tail, owner, row = curtain["tail"], curtain["which"], curtain["y"]
    ends = np.array([row[tail & (owner == k)].max() for k in np.unique(owner[tail])])
    assert len(np.unique(ends)) >= 5
    assert ends.max() == maps.TAIL_MAP_ROW + len(maps.TAIL_MAP) - 1
    assert ends.min() < ls.SKIRT_ROW + 6


def test_every_ribbon_keeps_at_least_one_column_at_every_row(strands):
    for k in np.flatnonzero(strands.ribbon):
        assert widths(strands, k).min() >= 1


def test_each_leaf_in_the_first_row_of_the_tails_hangs_from_the_skirt_just_above_it(covered):
    first = [col for col, dot in enumerate(maps.TAIL_MAP[0]) if dot != "."]
    assert first
    for col in first:
        above = covered[ls.SKIRT_ROW - 1 : ls.SKIRT_ROW + 1, max(col - 1, 0) : col + 2]
        assert above.any()  # a leaf of the skirt in the two rows over it, or just beside


def test_each_leaf_of_the_curtain_belongs_to_the_skirt_to_one_core_or_to_one_tail(strands, curtain):
    owner = curtain["which"]
    holders = {-1, *cores_of(strands).tolist(), *anchors_of(strands).tolist()}
    assert set(np.unique(owner).tolist()) == holders  # and every core and tail holds some
    assert curtain["u"].min() == 0.0
    assert curtain["u"].max() <= 1.0 + 1e-6


def test_the_two_tail_maps_are_well_formed_and_leave_the_same_dots_bare():
    shade, cover = maps.TAIL_MAP, maps.TAIL_COVER
    assert len(shade) == len(cover) == 19
    assert {len(row) for row in shade + cover} == {48}  # every row as long as the rest
    bare = [[dot == "." for dot in row] for row in shade]
    assert bare == [[dot == "." for dot in row] for row in cover]  # a leaf has a shade and a cover
    assert all(set(row) <= set(".0123456789") for row in shade)
    assert all(set(row) <= set(".123456789") for row in cover)  # a cover of 0 would be no leaf


def test_the_tail_maps_start_just_below_the_skirt_and_fit_within_the_curtain():
    assert maps.TAIL_MAP_ROW == ls.SKIRT_ROW + 1
    assert len(maps.TAIL_MAP[0]) <= ls.CURTAIN_END


def test_the_strand_maps_are_each_sixty_nine_rows_of_letters_and_dots_as_wide_as_the_curtain():
    for table in STRAND_MAPS:
        assert len(table) == 69
        assert {len(row) for row in table} == {ls.CURTAIN_END}
        assert all(set(row) <= set(LETTERS + ".") for row in table)
        assert any("." in row for row in table)  # some dots have no leaf...
        assert any(set(row) - {"."} for row in table)  # ...and some have one


def test_the_rows_that_the_tails_take_their_moments_from_lie_within_each_strand_map():
    for table in STRAND_MAPS:
        assert maps.STRANDS_ROW <= ls.FOOT[0] < ls.FOOT[1] <= maps.STRANDS_ROW + len(table)


def test_in_the_strand_maps_a_leaf_withers_no_later_than_it_falls_and_both_mark_the_same_dots():
    wilt, fall = ls.decode(maps.STRANDS_WILT), ls.decode(maps.STRANDS_FALL)
    both = (wilt >= 0) & (fall >= 0)
    assert both.any()
    assert (wilt[both] <= fall[both]).all()
    assert np.array_equal(wilt >= 0, fall >= 0)  # a leaf that falls was seen to wither


def test_the_leaves_return_from_the_start_of_spring_and_after_the_last_of_them_has_fallen():
    fall, back = ls.decode(maps.STRANDS_FALL), ls.decode(maps.STRANDS_RETURN)
    last_fall = maps.STRANDS_FALL_FROM + ls.TICK * fall.max()
    first_return = maps.STRANDS_RETURN_FROM + ls.TICK * back[back >= 0].min()
    assert last_fall + ls.TAIL_SHIFT[1] < ls.SPRING_FROM <= first_return


def test_the_sky_map_is_rows_of_letters_and_dots_as_wide_as_the_curtain_and_ends_before_spring():
    table = maps.STRANDS_SKY
    assert {len(row) for row in table} == {ls.CURTAIN_END}
    assert all(set(row) <= set(LETTERS + ".") for row in table)
    assert any("." in row for row in table) and any(set(row) - {"."} for row in table)
    assert (
        maps.STRANDS_SKY_FROM < maps.STRANDS_FALL_FROM
    )  # the first dots to show the sky come early
    assert maps.STRANDS_SKY_FROM + ls.TICK * ls.decode(table).max() < ls.SPRING_FROM
    assert maps.STRANDS_SKY_ROW + len(table) <= maps.STRANDS_ROW + len(maps.STRANDS_FALL)


def test_sky_from_reads_the_second_a_dot_shows_the_sky_and_gives_infinity_elsewhere(monkeypatch):
    monkeypatch.setattr(ls, "STRANDS_SKY", ("0a.", "..z"))
    monkeypatch.setattr(ls, "STRANDS_SKY_ROW", 10)
    monkeypatch.setattr(ls, "STRANDS_SKY_FROM", 9.0)
    x = np.array([0.0, 1.0, 2.0, 0.0, 2.0, 0.0, 3.0, -1.0, 1.0])
    y = np.array([10.0, 10.0, 10.0, 11.0, 11.0, 9.0, 10.0, 10.0, 12.0])
    seconds = ls.sky_from(x, y)
    assert seconds.dtype == np.float32
    assert seconds[[0, 1, 4]].tolist() == pytest.approx([9.0, 10.0, 12.5])  # letters 0, a and z
    assert np.isinf(seconds[[2, 3, 5, 6, 7, 8]]).all()  # dots with no letter, and dots off the map


def test_sky_from_takes_the_nearest_column_of_the_map_as_the_other_maps_do(monkeypatch):
    monkeypatch.setattr(ls, "STRANDS_SKY", ("05",))
    monkeypatch.setattr(ls, "STRANDS_SKY_ROW", 20)
    monkeypatch.setattr(ls, "STRANDS_SKY_FROM", 9.0)
    seconds = ls.sky_from(np.array([0.4, 0.6]), np.array([20.9, 20.0]))
    assert seconds.tolist() == pytest.approx([9.0, 9.5])  # the first column, then the second


def test_a_leaf_is_gone_by_the_second_the_sky_shows_at_its_dot_and_withers_before_it(grown):
    dots = grown[0]
    clear = ls.sky_from(dots["x"], dots["y"])
    shown = np.isfinite(clear)
    assert shown.sum() > 100 and not shown.all()  # under the crown's edge, and only there
    assert (dots["falls"][shown] <= clear[shown] + TOL).all()
    assert (dots["wilts"][shown] <= clear[shown] - ls.SKY_WILT + TOL).all()
    assert (dots["falls"][shown] < maps.STRANDS_FALL_FROM - ls.TICK).any()  # some go early


def test_leaves_where_the_sky_never_shows_keep_the_moments_of_the_fall_maps(monkeypatch, grown):
    dots = grown[0]
    clear = ls.sky_from(dots["x"], dots["y"])
    monkeypatch.setattr(ls, "STRANDS_SKY", ("." * ls.CURTAIN_END,))
    plain = grow()[0]  # the same leaves with no sky map: every moment as the fall maps give it
    free = ~np.isfinite(clear)
    assert free.any()
    assert np.array_equal(dots["wilts"][free], plain["wilts"][free])
    assert np.array_equal(dots["falls"][free], plain["falls"][free])
    assert (dots["falls"] <= plain["falls"]).all()  # and no leaf falls later for the sky map


def test_decode_reads_letters_as_tenths_in_base_62_and_a_dot_as_minus_one():
    tenths = ls.decode(("09az", "AZ.."))
    assert tenths.tolist() == [[0, 9, 10, 35], [36, 61, -1, -1]]


def test_decode_keeps_the_shape_of_each_strand_map_and_marks_only_its_dots_without_a_leaf():
    for table in STRAND_MAPS:
        tenths = ls.decode(table)
        bare = np.array([[dot == "." for dot in row] for row in table])
        assert tenths.shape == (len(table), len(table[0]))
        assert np.array_equal(tenths == -1.0, bare)
        assert tenths[~bare].min() >= 0.0 and tenths.max() <= 61.0


def test_filled_gives_a_dot_with_no_leaf_the_mean_of_the_dots_around_it_and_keeps_the_rest():
    tenths = np.array([[0, 0, 0], [0, -1, 8], [0, 0, 0]], np.float32)
    before = tenths.copy()
    done = ls.filled(tenths)
    assert done[1, 1] == pytest.approx(1.0)  # the eight dots around it: 8 / 8
    assert np.array_equal(done[before >= 0], before[before >= 0])
    assert np.array_equal(tenths, before)  # the map it was given is left as it was


def test_filled_reaches_across_a_gap_of_several_dots_from_the_nearest_dots_with_a_leaf():
    done = ls.filled(np.array([[2, -1, -1, -1, -1, 6]], np.float32))
    assert done.tolist() == [[2, 2, 2, 6, 6, 6]]


def test_filled_gives_every_dot_of_the_strand_maps_a_moment_between_the_mapped_ones():
    for table in STRAND_MAPS:
        tenths = ls.decode(table)
        mapped = tenths >= 0
        done = ls.filled(tenths)
        assert (done >= 0).all()
        assert np.array_equal(done[mapped], tenths[mapped])  # the mapped dots stay as they were
        assert tenths[mapped].min() <= done.min() and done.max() <= tenths[mapped].max()


def within_a_tick_below(seconds, letter_seconds):
    """Whether each moment lies up to one tick before the second that its letter says."""
    late = letter_seconds - seconds
    return (late >= -TOL) & (late < ls.TICK + TOL)


def test_a_leaf_on_a_mapped_dot_takes_the_second_of_its_letter_to_within_a_tick():
    tenths = ls.decode(maps.STRANDS_FALL)
    rows, cols = np.nonzero(tenths >= 0)
    x, y = cols.astype(np.float32), maps.STRANDS_ROW + rows
    no_tail = np.zeros(len(x), bool)
    seconds = ls.moments(x, y, no_tail, maps.STRANDS_FALL, maps.STRANDS_FALL_FROM, SEED)
    letter_seconds = maps.STRANDS_FALL_FROM + ls.TICK * tenths[rows, cols]
    late = letter_seconds - seconds
    assert seconds.dtype == np.float32
    assert within_a_tick_below(seconds, letter_seconds).all()
    assert late.min() < 0.1 * ls.TICK and late.max() > 0.9 * ls.TICK  # spread over the tick
    assert late.mean() == pytest.approx(ls.TICK / 2.0, abs=0.1 * ls.TICK)


def test_a_leafs_moment_is_the_same_for_the_same_seed_wherever_it_is_asked_for():
    x, y = np.arange(30, dtype=np.float32), 40 + np.arange(30)
    no_tail = np.zeros(30, bool)
    table, start = maps.STRANDS_FALL, maps.STRANDS_FALL_FROM
    first = ls.moments(x, y, no_tail, table, start, 3)
    assert np.array_equal(first, ls.moments(x, y, no_tail, table, start, 3))
    assert np.array_equal(first[::-1], ls.moments(x[::-1], y[::-1], no_tail, table, start, 3))
    assert not np.array_equal(first, ls.moments(x, y, no_tail, table, start, 4))


def test_the_tails_leaves_take_the_moments_of_rows_picked_at_random_from_the_foot_of_the_curtain():
    x, y = np.meshgrid(np.arange(20, dtype=np.float32), np.arange(84, 103))
    x, y = x.ravel(), y.ravel()
    tail = np.ones(len(x), bool)
    top, bottom = ls.FOOT[0] - maps.STRANDS_ROW, ls.FOOT[1] - 1 - maps.STRANDS_ROW  # map rows
    seconds = ls.moments(x, y, tail, ROW_LETTERS, ORIGIN, SEED)
    own_rows = ls.moments(x, y, ~tail, ROW_LETTERS, ORIGIN, SEED)
    assert seconds.min() > ORIGIN + (top - 1) * ls.TICK - TOL
    assert seconds.max() <= ORIGIN + bottom * ls.TICK + TOL
    assert seconds.min() < ORIGIN + (top + 3) * ls.TICK  # picked from all over those rows,
    assert seconds.max() > ORIGIN + (bottom - 3) * ls.TICK  # not from one of them
    assert own_rows.min() > seconds.max()  # a leaf that is not a tail's reads the rows it is in


def test_leaves_beyond_the_last_column_of_a_map_take_the_moment_of_a_column_picked_at_random():
    x, y = np.meshgrid(np.arange(98, 118, dtype=np.float32), np.arange(40, 60))
    x, y = x.ravel(), y.ravel()
    last = len(COLUMN_LETTERS[0]) - 1
    seconds = ls.moments(x, y, np.zeros(len(x), bool), COLUMN_LETTERS, ORIGIN, SEED)
    assert seconds.min() > ORIGIN - ls.TICK - TOL  # the first column is the first it could read
    assert seconds.max() <= ORIGIN + last * ls.TICK + TOL  # and the last column the last
    assert seconds.min() < ORIGIN + 2 * ls.TICK  # it picks from all across the map
    assert seconds.max() > ORIGIN + (last - 2) * ls.TICK


def test_leaves_outside_a_map_read_its_nearest_row_and_column():
    still, no_tail = np.zeros(3, np.float32), np.zeros(3, bool)
    rows = np.array([0, maps.STRANDS_ROW - 5, 500])
    by_row = ls.moments(still, rows, no_tail, ROW_LETTERS, ORIGIN, SEED)
    assert within_a_tick_below(by_row[:2], ORIGIN).all()  # above it: the first row, letter 0
    assert within_a_tick_below(by_row[2:], ORIGIN + 61 * ls.TICK).all()  # below: the last, Z
    left = np.array([-8.0, -3.0, 0.0], np.float32)  # the skirt reaches past the picture
    by_col = ls.moments(left, np.full(3, 50), no_tail, COLUMN_LETTERS, ORIGIN, SEED)
    assert within_a_tick_below(by_col, ORIGIN).all()


def test_a_leaf_on_a_dot_with_no_leaf_in_the_map_takes_the_mean_of_the_dots_around_it():
    x, y = np.array([1.0], np.float32), np.array([maps.STRANDS_ROW])
    seconds = ls.moments(x, y, np.zeros(1, bool), ("2.4",), ORIGIN, SEED)
    assert within_a_tick_below(seconds, ORIGIN + 3 * ls.TICK).all()  # between its 2 and its 4


def test_tail_grid_reads_each_leaf_as_a_shade_and_a_cover_out_of_nine_and_has_none_elsewhere():
    shade, cover = ls.tail_grid()
    want_shade, want_cover = np.zeros(shade.shape), np.zeros(cover.shape)
    for (row, col), (leaf_shade, leaf_cover) in mapped_leaves().items():
        want_shade[row - maps.TAIL_MAP_ROW, col] = leaf_shade
        want_cover[row - maps.TAIL_MAP_ROW, col] = leaf_cover
    assert shade.shape == cover.shape == (len(maps.TAIL_MAP), len(maps.TAIL_MAP[0]))
    assert np.allclose(shade, want_shade) and np.allclose(cover, want_cover)
    assert np.count_nonzero(cover) == len(mapped_leaves())  # no cover where there is no leaf


def test_the_tail_leaves_of_the_curtain_are_exactly_the_leaves_of_the_maps(curtain):
    tail = curtain["tail"]
    leaves = zip(
        curtain["y"][tail].tolist(),
        curtain["x"][tail].tolist(),
        curtain["shade"][tail].tolist(),
        curtain["cover"][tail].tolist(),
        strict=True,
    )
    found = {(row, col): (shade, cover) for row, col, shade, cover in leaves}
    assert len(found) == tail.sum()  # no two of them share a dot
    wanted = mapped_leaves()
    assert found.keys() == wanted.keys()
    for dot, leaf in wanted.items():
        assert found[dot] == pytest.approx(leaf, abs=1e-6)
    assert (curtain["u"][tail] == 0.5).all()  # as mapped: half way down, never at a tip


def test_each_tail_leaf_belongs_to_the_tail_anchor_nearest_to_its_column(strands, curtain):
    anchors = anchors_of(strands)
    tail, owner, x = curtain["tail"], curtain["which"], curtain["x"]
    assert np.array_equal(tail, np.isin(owner, anchors))  # a tail's leaf is held by an anchor
    assert set(owner[tail].tolist()) == set(anchors.tolist())  # and each anchor holds some
    gaps = np.abs(x[tail][:, None] - strands.x0[anchors][None, :])
    assert (np.abs(x[tail] - strands.x0[owner[tail]]) <= gaps.min(axis=1)).all()


def test_below_the_skirts_last_row_only_the_leaves_of_the_tails_hang(curtain, skirt_ends):
    skirt, below = curtain["which"] < 0, curtain["y"] > ls.SKIRT_ROW
    assert skirt.any() and below.any()
    assert not (skirt & below).any()  # none of the skirt's own lie below its row
    assert curtain["tail"][below].all()  # what hangs there is the tails'...
    assert (curtain["y"][curtain["tail"]] > ls.SKIRT_ROW).all()  # ...and all of the tails'
    assert curtain["y"][skirt].max() == ls.SKIRT_ROW  # the skirt does reach its row
    assert skirt_ends.max() <= ls.SKIRT_ROW  # however ragged its edge


def test_grown_strands_are_deterministic(grown):
    again = grow()
    assert grown[0].keys() == again[0].keys()
    for key in grown[0]:
        assert np.array_equal(grown[0][key], again[0][key])
    assert np.array_equal(grown[1], again[1])
    assert np.array_equal(grown[2], again[2])


def test_grown_strands_give_one_shade_and_one_top_per_leaf(grown):
    dots, shade, top = grown
    n = len(dots["x"])
    per_leaf = ("y", "wilts", "falls", "returns", "tint", "alpha", "boost", "veil", "edge")
    per_leaf += ("rhythm", "gain")
    assert set(dots) == {"x", *per_leaf}  # no "fall" any more: each leaf has its moments
    assert all(len(dots[k]) == n for k in per_leaf)
    assert len(shade) == len(top) == n
    assert dots["tint"].shape == (n, 3)
    assert dots["rhythm"].shape == (n, 4)  # whole turns, phase, size, and the turns the year lacks
    assert shade.dtype == np.float32
    assert shade.min() >= 0.0 and shade.max() <= 1.0
    assert dots["y"].min() == CROWN_ROW - ls.MASS_ABOVE  # none hang above the skirt's first row


def test_grown_strands_say_how_much_haze_shows_through_each_leaf_but_not_the_clusters(grown):
    dots = grown[0]
    assert dots["veil"].dtype == np.float32
    assert dots["veil"].min() >= 0.0 and dots["veil"].max() <= 1.0
    assert (dots["veil"] > 0).any()
    assert (dots["veil"][dots["x"] >= ls.CURTAIN_END] == 0.0).all()


def test_grown_strands_say_how_far_each_leaf_swings(grown):
    gain = grown[0]["gain"]
    assert gain.dtype == np.float32
    assert gain.min() >= 1.0 - 1e-6
    most = max(swing for _, swing in ls.TAILS)
    assert gain.max() <= most + 1e-6
    assert gain.max() > 1.0 + 0.7 * (most - 1.0)  # the tails that swing furthest do get there


def test_the_haze_never_veils_the_tails_leaves_though_it_would_the_dark_ones(grown, grown_tail):
    dots, shade, _ = grown
    assert grown_tail.any()
    assert (dots["veil"][grown_tail] == 0.0).all()
    where = grown_tail
    would = ls.veiled_leaves(dots["x"][where], dots["y"][where], shade[where], SEED)
    assert (would > 0.0).any()  # the veil would reach some of them, were they not the tails'


def test_the_tails_leaves_have_no_boost_and_all_the_other_leaves_have_one(grown, grown_tail):
    boost = grown[0]["boost"]
    assert grown_tail.any() and not grown_tail.all()
    assert (boost[grown_tail] == 0.0).all()
    assert (boost[~grown_tail] == 1.0).all()


def test_the_alpha_of_a_tail_leaf_is_the_cover_that_the_map_gives_it(grown, grown_tail):
    dots = grown[0]
    wanted = mapped_leaves()
    rows, cols = dots["y"][grown_tail].tolist(), dots["x"][grown_tail].tolist()
    cover = np.array([wanted[row, int(col)][1] for row, col in zip(rows, cols, strict=True)])
    assert np.allclose(dots["alpha"][grown_tail], cover)
    assert (dots["alpha"][grown_tail] < 1.0).any()  # some let the background through


def test_leaves_thin_out_towards_the_tips(grown):
    rows = grown[0]["y"]
    near_top = np.count_nonzero((rows >= 55) & (rows < 65))
    near_tips = np.count_nonzero((rows >= 90) & (rows < 100))
    assert near_tips < near_top


def test_every_leaf_withers_before_it_falls_and_falls_at_a_second_of_its_own_in_autumn(grown):
    wilts, falls = grown[0]["wilts"], grown[0]["falls"]
    assert wilts.dtype == falls.dtype == np.float32
    assert (wilts <= falls).all()  # a leaf turns tan before it falls
    assert falls.min() > maps.STRANDS_SKY_FROM - ls.TICK - TOL  # none before the first map starts
    assert falls.max() < ls.SPRING_FROM  # all gone before the spring comes
    assert np.ptp(falls) > 2.0  # over seconds, not all at once
    assert len(np.unique(falls)) > len(falls) // 2  # each at a moment of its own


def test_tips_lose_their_leaves_before_the_tops(grown, grown_tail):
    dots = grown[0]
    skirt = ~grown_tail & (dots["x"] < ls.CURTAIN_END)
    tops, foot = skirt & (dots["y"] < 60), skirt & (dots["y"] >= 70)
    assert tops.any() and foot.any()
    for key in ("wilts", "falls"):
        assert dots[key][foot].mean() < dots[key][tops].mean()  # the foot of the skirt goes first
    assert dots["wilts"][grown_tail].mean() < dots["wilts"][foot].mean()  # and the tails first


def test_each_leaf_of_the_skirt_takes_the_moments_mapped_for_the_dot_it_lies_on(grown, grown_tail):
    dots = grown[0]
    skirt = ~grown_tail & (dots["x"] < ls.CURTAIN_END)
    col = np.clip(np.floor(dots["x"][skirt] + 0.5).astype(int), 0, ls.CURTAIN_END - 1)
    row = np.clip(dots["y"][skirt] - maps.STRANDS_ROW, 0, len(maps.STRANDS_WILT) - 1)
    mapped = {
        "wilts": (maps.STRANDS_WILT, maps.STRANDS_FALL_FROM),
        "falls": (maps.STRANDS_FALL, maps.STRANDS_FALL_FROM),
        "returns": (maps.STRANDS_RETURN, maps.STRANDS_RETURN_FROM),
    }
    clear = ls.sky_from(dots["x"][skirt], dots["y"][skirt])  # where the sky shows early, gone early
    # the thaw is stretched: the latest returns are held to the second that LEAF_LAST plays at
    last = np.float32(warp("leaf", np.float32(ls.LEAF_LAST)))
    for key, (table, start) in mapped.items():
        letter_seconds = start + ls.TICK * ls.filled(ls.decode(table))[row, col]
        if key != "returns":
            letter_seconds = np.minimum(
                letter_seconds, clear - (ls.SKY_WILT if key == "wilts" else 0.0)
            )
        seconds = dots[key][skirt]
        held = seconds < (last if key == "returns" else ls.LEAF_LAST)  # the latest are held back
        if key == "returns":  # the second of the old year that plays at each new return second
            seconds = unwarp("leaf", seconds)
        assert within_a_tick_below(seconds[held], letter_seconds[held]).all()


def test_the_tails_wither_earlier_and_fall_later_than_the_same_lookup_gives_other_leaves(
    monkeypatch, grown, grown_tail
):
    dots = grown[0]
    earlier, later = ls.TAIL_SHIFT
    assert earlier < 0.0 < later
    monkeypatch.setattr(ls, "TAIL_SHIFT", (0.0, 0.0))
    plain = grow()[0]  # the same leaves, looked up the same way, but with no shift for the tails
    tail = grown_tail.astype(np.float32)
    assert np.allclose(dots["wilts"] - plain["wilts"], earlier * tail, atol=TOL)
    assert np.allclose(dots["falls"] - plain["falls"], later * tail, atol=TOL)
    assert np.array_equal(dots["returns"], plain["returns"])  # they grow back as the rest do


def test_every_leaf_grows_back_in_spring_after_the_last_leaf_has_fallen(grown):
    dots = grown[0]
    assert dots["returns"].dtype == np.float32
    assert dots["returns"].min() > ls.SPRING_FROM
    assert dots["returns"].min() > dots["falls"].max()
    assert np.ptp(dots["returns"]) > 1.5  # over seconds, not all at once


def test_no_leaf_grows_back_after_the_last_second_allowed_and_the_latest_are_held_to_it(grown):
    returns = grown[0]["returns"]
    latest = maps.STRANDS_RETURN_FROM + ls.TICK * ls.decode(maps.STRANDS_RETURN).max()
    last = np.float32(warp("leaf", np.float32(ls.LEAF_LAST)))  # LEAF_LAST is of the old year
    assert ls.LEAF_LAST < last < ls.YEAR
    assert latest > ls.LEAF_LAST  # the measured moments go past it...
    assert returns.max() <= last
    assert (returns == last).any()  # ...so the latest leaves are held to it


def test_each_leaf_has_a_rhythm_of_whole_turns_a_year_a_phase_and_a_signed_size(grown):
    rhythm = grown[0]["rhythm"]
    turns, phase, size, short = rhythm.T
    assert rhythm.dtype == np.float32
    assert np.array_equal(turns, np.round(turns)) and turns.min() >= 1.0  # whole in the old year
    year = turns * ls.YEAR / LEGACY + short  # the turns in the new year, with those it lacks
    assert np.abs(short).max() <= 0.5 + 1e-6
    assert np.allclose(year, np.round(year), atol=1e-4)  # whole: the loop closes
    assert phase.min() >= 0.0 and phase.max() <= 2.0 * np.pi + 1e-6
    assert np.abs(size).max() <= 1.0
    assert 0.4 < np.mean(size > 0.0) < 0.6  # about half turn into the light, half into shade
    assert len(np.unique(phase)) > len(phase) // 2  # each at a phase of its own


def test_grown_strands_say_how_far_each_leaf_lies_in_the_crowns_shade(grown):
    dots = grown[0]
    edge, x, y = dots["edge"], dots["x"], dots["y"]
    assert edge.dtype == np.float32 and edge.min() >= 0.0 and edge.max() <= 1.0
    under_it = (x <= ls.EDGE_COLS[0]) & (y <= CROWN_ROW + ls.EDGE_DEPTH[0])
    assert under_it.any() and (edge[under_it] == 1.0).all()  # just under its edge: all the way
    assert (edge[x >= ls.EDGE_COLS[1]] == 0.0).all()  # none to the right of the dark edge
    assert (edge[y >= CROWN_ROW + ls.EDGE_DEPTH[1]] == 0.0).all()  # nor far below it
    assert ((edge > 0.0) & (edge < 1.0)).any()  # and some in between


def measured_digits():
    """The measured light of the skirt as numbers from 0 to 1, one row per patch."""
    return np.array([[int(d) for d in row] for row in ls.SKIRT_LIGHT]) / 9.0


def test_the_measured_light_has_one_digit_for_each_patch_of_the_curtain():
    assert len(ls.SKIRT_LIGHT) == (ls.SKIRT_ROW + 1 - ls.SKIRT_LIGHT_ROW) // 2
    assert all(len(row) == ls.CURTAIN_END for row in ls.SKIRT_LIGHT)
    assert all(set(row) <= set("0123456789") for row in ls.SKIRT_LIGHT)


def test_skirt_light_reads_the_digit_of_the_patch_that_each_leaf_lies_in():
    digits = measured_digits()
    x = np.array([0.0, 20.2, 57.0, 33.0, 12.4], np.float32)
    y = np.array([36, 50, 83, 61, 70])
    row = (y - ls.SKIRT_LIGHT_ROW) // 2
    assert np.allclose(ls.skirt_light(x, y), digits[row, np.floor(x + 0.5).astype(int)])


def test_a_patch_of_the_measured_light_is_two_rows_high_and_one_column_wide():
    light = ls.skirt_light(np.full(4, 30.0, np.float32), np.array([60, 61, 62, 63]))
    assert light[0] == light[1] and light[2] == light[3]  # two rows to a patch
    cols = np.arange(ls.CURTAIN_END, dtype=np.float32)
    assert len(np.unique(ls.skirt_light(cols, np.full(len(cols), 56)))) > 3  # one to a column


def test_skirt_light_holds_at_the_edges_of_the_map_and_below_its_last_row_keeps_that_rows_light():
    y = np.full(3, 40)
    left = ls.skirt_light(np.array([-8.0, -1.0, 0.0], np.float32), y)
    right = ls.skirt_light(np.array([57.0, 60.0, 90.0], np.float32), y)
    assert (left == left[0]).all() and (right == right[0]).all()
    above = ls.skirt_light(np.full(2, 20.0, np.float32), np.array([20, ls.SKIRT_LIGHT_ROW]))
    assert above[0] == above[1]  # above the first row of the map, it is that row's
    x = np.linspace(0.0, 50.0, 9, dtype=np.float32)
    last = measured_digits()[-1][np.floor(x + 0.5).astype(int)]
    for row in (ls.SKIRT_ROW + 1, ls.SKIRT_ROW + 20):  # below the map: the light of its last row
        assert np.allclose(ls.skirt_light(x, np.full(9, row)), last)


def test_the_skirt_leaves_follow_the_measured_light_within_their_strays(curtain):
    x = curtain["x"].astype(np.float32)
    inside = (curtain["y"] >= 40) & (curtain["y"] <= ls.SKIRT_ROW) & (x >= 0)
    light = ls.skirt_light(x, curtain["y"])
    assert np.corrcoef(light[inside], curtain["shade"][inside])[0, 1] > 0.8
    assert curtain["shade"].min() >= 0.0 and curtain["shade"].max() <= 1.0


def test_the_gaps_are_darker_low_in_the_skirt_than_higher_up_where_the_hill_shows(curtain):
    shade, y, x = curtain["shade"], curtain["y"], curtain["x"]
    high = (y >= 60) & (y < 70) & (x >= 0)
    low = (y >= 72) & (y <= ls.SKIRT_ROW) & (x >= 0)
    assert shade[high].mean() > shade[low].mean() + 0.1
    assert np.mean(shade[low] < 0.25) > np.mean(shade[high] < 0.25) + 0.15


def test_the_cluster_light_runs_through_the_measured_rows_and_holds_beyond_them():
    rows = ls.CLUSTER_LIGHT_ROW + 8.0 * np.arange(len(ls.CLUSTER_LIGHT))
    assert np.allclose(ls.cluster_light(rows), np.array(ls.CLUSTER_LIGHT) / 100.0)
    assert ls.cluster_light(np.array([0.0]))[0] == pytest.approx(ls.CLUSTER_LIGHT[0] / 100.0)
    assert ls.cluster_light(np.array([200.0]))[0] == pytest.approx(ls.CLUSTER_LIGHT[-1] / 100.0)
    halfway = ls.cluster_light(np.array([rows[0] + 4.0]))[0]
    assert halfway == pytest.approx((ls.CLUSTER_LIGHT[0] + ls.CLUSTER_LIGHT[1]) / 200.0)


def test_the_cluster_leaves_vary_in_shade_about_the_measured_light(strands):
    cluster = ls.hang_cluster(strands, SEED)
    shade = cluster["shade"]
    assert shade.min() >= 0.0 and shade.max() <= 1.0
    assert shade.std() > 0.1
    assert np.array_equal(shade, ls.hang_cluster(strands, SEED)["shade"])


def test_the_cluster_leaves_belong_to_no_tail_and_cover_the_whole_of_their_dot(strands):
    cluster = ls.hang_cluster(strands, SEED)
    assert len(cluster["x"]) > 0
    assert cluster["tail"].dtype == bool and not cluster["tail"].any()
    assert (cluster["cover"] == 1.0).all()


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


def veiled(row, shade=0.0, count=4000, spread=90.0):
    """`veiled_leaves` for leaves of one shade and one row, along the picture from 0 to `spread`."""
    x = np.linspace(0.0, spread, count).astype(np.float32)
    shades = np.full(count, shade, np.float32)
    return x, ls.veiled_leaves(x, np.full(count, row), shades, SEED)


def test_haze_shows_through_most_of_the_dark_leaves_where_the_light_hillside_is_behind():
    x, haze = veiled(row=60)
    curtain = x < ls.CURTAIN_END
    assert haze.dtype == np.float32
    assert np.mean(haze[curtain] > 0) == pytest.approx(ls.VEIL[0], abs=0.07)
    assert np.allclose(np.unique(haze[curtain]), [0.0, ls.VEIL[2]])


def test_haze_does_not_show_through_leaves_that_are_light_or_in_rows_without_it():
    _, light = veiled(row=60, shade=ls.VEIL[1] + 0.05)
    _, high = veiled(row=ls.VEIL_ROWS[0] - 5)
    assert (light == 0.0).all()
    assert (high == 0.0).all()


def test_haze_is_rarer_in_the_rows_where_the_dark_gaps_are_and_common_at_the_foot_of_the_skirt():
    share = {row: np.mean(veiled(row)[1][:2600] > 0) for row in (60, 75, ls.SKIRT_ROW)}
    assert share[75] < 0.2 < 0.8 < share[60]
    assert share[ls.SKIRT_ROW] > 0.95


def test_haze_never_shows_through_the_cluster_leaves():
    x, haze = veiled(row=60, spread=120.0)
    assert (haze[x >= ls.CURTAIN_END] == 0.0).all()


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


def coloured(count, **entries):
    """The entries that `aged_colour` and `turning` read, for `count` plain leaves: not in the
    crown's shade, not veiled, no stray from the colour ramp, never turning in the wind; they
    wither at 12 seconds and grow back at 19."""
    plain = {
        "edge": np.zeros(count, np.float32),
        "veil": np.zeros(count, np.float32),
        "tint": np.zeros((count, 3), np.float32),
        "wilts": np.full(count, 12.0, np.float32),
        "returns": np.full(count, 19.0, np.float32),
        "rhythm": np.zeros((count, 4), np.float32),
    }
    return plain | entries


def fluttering(*leaves):
    """The entry that `turning` reads for leaves given as (whole turns a 21 s year, phase, size)
    and, if the turns do not fit the 28 s year, the turns it lacks of a whole count."""
    return {"rhythm": np.array([(*leaf, 0.0)[:4] for leaf in leaves], np.float32)}


def test_haze_shows_through_a_veiled_leaf_in_summer_and_not_at_all_by_autumn():
    leaf = np.array([[0.2, 0.3, 0.1], [0.2, 0.3, 0.1]], np.float32)
    dots = coloured(2, veil=np.array([0.0, 1.0], np.float32))
    on = np.ones(2, bool)
    haze = np.array(ls.HAZE, np.float32) / 255.0
    summer = ls.aged_colour(leaf, dots, on, BEFORE_WITHER, 0.0)
    assert np.array_equal(summer[0], leaf[0])  # a leaf that is not veiled stays as it was
    assert np.allclose(summer[1], haze)  # one that is wholly veiled is the haze's colour
    assert np.allclose(ls.aged_colour(leaf, dots, on, BEFORE_WITHER, 1.0), leaf)  # none by autumn
    midway = ls.aged_colour(leaf, dots, on, BEFORE_WITHER, 0.5)
    assert np.allclose(midway[1], (leaf[1] + haze) / 2.0)


def test_a_leaf_turns_tan_as_it_withers_and_is_as_it_was_before():
    leaf = np.array([[0.2, 0.35, 0.15]] * 3, np.float32)
    dots, on = coloured(3), np.ones(3, bool)
    tan = ls.WILT[3] * leaf.mean(axis=1, keepdims=True) + np.array(ls.WILTED, np.float32) / 255.0
    sooner, then, later = (12.0 + k * ls.WILT[0] for k in (-1, 0, 1))  # round its moment, 12
    before = ls.aged_colour(leaf, dots, on, sooner, 1.0)
    midway = ls.aged_colour(leaf, dots, on, then, 1.0)
    after = ls.aged_colour(leaf, dots, on, later, 1.0)
    assert np.allclose(before, leaf)  # not yet
    assert np.allclose(midway, leaf + (tan - leaf) * ls.WILT[1] / 2.0)  # half way at its moment
    assert np.allclose(after, leaf + (tan - leaf) * ls.WILT[1])  # as far as it goes
    assert (np.linalg.norm(after - tan, axis=1) < np.linalg.norm(leaf - tan, axis=1)).all()
    assert (after[:, 0] - after[:, 2] > leaf[:, 0] - leaf[:, 2]).all()  # redder than it is blue


def test_a_withered_leaf_keeps_part_of_its_own_stray_from_the_colour_ramp():
    leaf = np.full((2, 3), 0.4, np.float32)
    stray = np.array([[0.0, 0.0, 0.0], [0.4, -0.4, 0.2]], np.float32)
    dots, on = coloured(2, tint=stray), np.ones(2, bool)
    for turn in (0.0, 1.0):
        before = ls.aged_colour(leaf, dots, on, 12.0 - ls.WILT[0], turn)
        after = ls.aged_colour(leaf, dots, on, 12.0 + ls.WILT[0], turn)
        assert np.allclose(before[0], before[1])  # the stray shows only once the leaf withers
        kept = stray[1] * ls.tint_scale(turn) * ls.WILT[4]
        assert np.allclose(after[1] - after[0], kept)


def test_a_leaf_that_has_just_grown_back_is_olive_and_ripens_to_its_own_colour_with_age():
    second = FINISH[0]  # before the end of the year forces every leaf to ripen
    ripe = max(ls.FRESH[0] / ls.FRESH[1], 3.0)  # the age at which no olive or lime is left
    ages = np.array([0.0, 0.35, 0.7, 1.05]) * ripe
    leaf = np.array([[0.2, 0.35, 0.15]] * 4, np.float32)
    dots = coloured(4, returns=(second - ages).astype(np.float32))
    colour = ls.aged_colour(leaf, dots, np.ones(4, bool), second, 1.0)
    olive = np.array(ls.FRESH_COLOURS[0], np.float32) / 255.0
    off = np.abs(colour - leaf).sum(axis=1)  # how far each is from its own colour
    lime = newborn(0.0, second)[0] * LIME  # a newborn leaf is lime as well
    first = leaf[0] + (olive - leaf[0]) * ls.FRESH[0]
    assert np.allclose(colour[0] - lime, first)  # olive at first
    assert off[0] > off[1] > off[2] > 0.0  # and less so with age
    assert np.allclose(colour[3], leaf[3])  # ripe, and not tan: a leaf grown back has not withered


def test_a_leaf_in_the_crowns_shade_is_shifted_from_its_colour_by_the_edge_tint():
    leaf = np.full((3, 3), 0.4, np.float32)
    dots = coloured(3, edge=np.array([0.0, 0.5, 1.0], np.float32))
    on = np.ones(3, bool)
    summer_shift, autumn_shift = np.array(ls.EDGE_TINT, np.float32) / 255.0
    summer = ls.aged_colour(leaf, dots, on, BEFORE_WITHER, 0.0)
    autumn = ls.aged_colour(leaf, dots, on, BEFORE_WITHER, 1.0)
    assert np.allclose(summer[0], leaf[0]) and np.allclose(autumn[0], leaf[0])  # not in its shade
    assert np.allclose(summer[1:] - leaf[1:], np.outer([0.5, 1.0], summer_shift))
    assert np.allclose(autumn[1:] - leaf[1:], np.outer([0.5, 1.0], autumn_shift))


def test_aged_colour_gives_a_colour_to_each_leaf_that_is_on_and_reads_only_those_leaves():
    leaf = np.full((2, 3), 0.4, np.float32)
    dots = coloured(3, edge=np.array([0.0, 1.0, 0.0], np.float32))  # the one that is off: in shade
    on = np.array([True, False, True])
    colour = ls.aged_colour(leaf, dots, on, BEFORE_WITHER, 0.0)
    assert colour.shape == (2, 3)
    assert np.allclose(colour, leaf)


def test_a_leaf_at_the_peak_of_its_turn_turns_by_its_size_times_the_reach_of_the_season():
    dots = fluttering((8, PEAK, 0.9), (8, PEAK, -0.6), (8, REST, 0.9))
    on = np.ones(3, bool)
    summer, autumn = ls.FLUTTER[:2]
    for turn, reach in ((0.0, summer), (0.5, (summer + autumn) / 2.0), (1.0, autumn)):
        turned = ls.turning(dots, on, 0.0, turn)
        assert turned.shape == (3,)
        assert np.allclose(turned, [0.9 * reach, -0.6 * reach, 0.0], atol=1e-5)


def test_a_leaf_turns_only_now_and_then_and_comes_round_again_as_often_as_it_has_turns_a_year():
    dots, on = fluttering((9, 0.4, 0.8)), np.ones(1, bool)
    seconds = np.linspace(0.0, ls.YEAR, 1000, endpoint=False)

    def turned_after(wait):
        return np.array([ls.turning(dots, on, second + wait, 0.0)[0] for second in seconds])

    turned = turned_after(0.0)
    assert 0.1 < np.mean(turned != 0.0) < 0.25  # it turns for a fifth of the time or less
    # nine turns of the old 21 s year are twelve whole turns of this one, so none is lacking
    assert np.allclose(turned_after(ls.YEAR / 12.0), turned, atol=1e-3)
    assert np.allclose(turned_after(ls.YEAR), turned, atol=1e-3)  # and the same a year later


def test_a_leaf_whose_turns_do_not_fit_the_year_is_nudged_onto_a_whole_count_after_the_thaw():
    # Arrange: eight turns of the old year are 10 2/3 of this one: the loop lacks a third
    short = round(8 * ls.YEAR / LEGACY) - 8 * ls.YEAR / LEGACY
    dots, on = fluttering((8, 0.4, 0.8, short)), np.ones(1, bool)
    seconds = np.linspace(0.0, ls.YEAR, 4000, endpoint=False)

    # Act
    turned = np.array([ls.turning(dots, on, second, 0.0)[0] for second in seconds]) != 0.0
    bouts = np.count_nonzero(turned & ~np.roll(turned, 1))
    thaw = seconds < THAW
    plain = fluttering((8, 0.4, 0.8))  # as the old year had it
    old = np.array([ls.turning(plain, on, second, 0.0)[0] for second in seconds[thaw]])

    # Assert: eleven whole turns, the first ones exactly the old year's, and the loop closes
    assert bouts == round(8 * ls.YEAR / LEGACY) == 11
    assert np.array_equal(old != 0.0, turned[thaw])
    assert ls.turning(dots, on, ls.YEAR - 1e-6, 0.0)[0] == pytest.approx(
        ls.turning(dots, on, 0.0, 0.0)[0], abs=1e-3
    )


def test_at_any_second_most_leaves_are_still_and_those_that_turn_do_so_both_ways(grown):
    dots = grown[0]
    every = np.ones(len(dots["x"]), bool)
    for second in (0.0, 4.2, 9.9, 15.5):
        turned = ls.turning(dots, every, second, 0.0)
        assert turned.shape == (len(every),)
        assert np.mean(turned == 0.0) > 0.7  # most are still
        assert (turned > 0.0).any() and (turned < 0.0).any()  # into the light and into shade
        assert np.abs(turned).max() <= ls.FLUTTER[0]  # and none turns further than the reach


def test_leaves_turn_less_far_in_autumn_than_in_summer_by_the_ratio_of_the_two_reaches(grown):
    dots = grown[0]
    every = np.ones(len(dots["x"]), bool)
    summer, autumn = ls.turning(dots, every, 7.0, 0.0), ls.turning(dots, every, 7.0, 1.0)
    assert ls.FLUTTER[1] < ls.FLUTTER[0]
    assert (summer != 0.0).any()
    assert (np.abs(autumn) <= np.abs(summer) + 1e-7).all()
    assert np.allclose(autumn, summer * ls.FLUTTER[1] / ls.FLUTTER[0], atol=1e-6)


def test_every_leaf_is_turned_as_far_at_the_end_of_the_loop_as_at_its_start(grown):
    dots = grown[0]
    every = np.ones(len(dots["x"]), bool)
    for turn in (0.0, 1.0):
        start = ls.turning(dots, every, 0.0, turn)
        assert (start != 0.0).any()
        assert np.allclose(start, ls.turning(dots, every, ls.YEAR - 1e-6, turn), atol=1e-3)


def test_a_leaf_turns_the_same_wherever_it_is_asked_for_and_only_the_leaves_on_are_asked(grown):
    dots = grown[0]
    on = ls.leaves_on(dots, 12.5)
    every = np.ones(len(on), bool)
    turned = ls.turning(dots, on, 3.3, 0.0)
    assert 0 < on.sum() < len(on)
    assert turned.shape == (on.sum(),)
    assert np.array_equal(turned, ls.turning(dots, every, 3.3, 0.0)[on])


def test_a_leaf_that_turns_is_lighter_or_darker_by_a_share_of_its_own_lightness_and_keeps_its_hue():
    leaf = np.array([[0.2, 0.35, 0.15]] * 4, np.float32)
    leaves = (8, PEAK, 0.5), (8, PEAK, -0.5), (8, REST, 0.5), (8, REST, -0.5)
    dots, on = coloured(4, **fluttering(*leaves)), np.ones(4, bool)
    aged = ls.aged_colour(leaf, dots, on, 0.0, 0.0)
    now = ls.leaf_colour(leaf, dots, on, 0.0, 0.0)
    share = 0.5 * ls.FLUTTER[0]
    assert np.allclose(now[0], aged[0] * (1.0 + share), atol=1e-5)  # into the light: lighter
    assert np.allclose(now[1], aged[1] * (1.0 - share), atol=1e-5)  # into shade: darker
    assert np.allclose(now[2:], aged[2:])  # between turns: as it was
    for turned in now[:2]:  # lighter or darker, the colour keeps its proportions
        assert np.allclose(turned / turned.sum(), aged[0] / aged[0].sum(), atol=1e-6)


def test_leaf_colour_is_the_aged_colour_made_lighter_or_darker_by_the_turning(grown):
    dots = grown[0]
    rng = np.random.default_rng(4)
    for second, turn in ((0.0, 0.0), (7.3, 0.0), (12.5, 1.0), (19.9, 1.0)):
        on = ls.leaves_on(dots, second)
        leaf = rng.random((int(on.sum()), 3)).astype(np.float32)
        aged = ls.aged_colour(leaf, dots, on, second, turn)
        turned = ls.turning(dots, on, second, turn)
        colour = ls.leaf_colour(leaf, dots, on, second, turn)
        assert colour.shape == (on.sum(), 3) and np.isfinite(colour).all()
        assert (turned != 0.0).any()  # some are turning, so this is more than the aged colour
        assert np.allclose(colour, aged * (1.0 + turned)[:, None])


def test_edge_share_is_all_the_way_just_below_the_crowns_edge_and_gone_beyond_the_edge_depth():
    near, far = ls.EDGE_DEPTH
    depth = np.array([-2.0, 0.0, near, (near + far) / 2.0, far, far + 5.0], np.float32)
    x = np.full(len(depth), 10.0, np.float32)
    share = ls.edge_share(x, CROWN_ROW + depth, np.full(W, CROWN_ROW, np.float32))
    assert share.dtype == np.float32
    assert np.allclose(share, [1.0, 1.0, 1.0, 0.5, 0.0, 0.0])  # even above its edge: in the shade


def test_edge_share_follows_the_crowns_edge_in_each_column():
    near, far = ls.EDGE_DEPTH
    crown = np.where(np.arange(W) < 20, 30.0, 45.0).astype(np.float32)  # the edge steps down
    y = np.full(2, 30.0 + near + (far - near) / 4.0, np.float32)  # a quarter of the way to `far`
    share = ls.edge_share(np.array([10.0, 30.0], np.float32), y, crown)
    assert np.allclose(share, [0.75, 1.0])  # far below the first edge, and above the second


def test_edge_share_fades_out_towards_the_right_and_is_gone_beyond_the_dark_edge():
    near, far = ls.EDGE_COLS
    x = np.array([0.0, near, (near + far) / 2.0, far, far + 10.0], np.float32)
    y = np.full(len(x), CROWN_ROW + 1.0, np.float32)
    share = ls.edge_share(x, y, np.full(W, CROWN_ROW, np.float32))
    assert np.allclose(share, [1.0, 1.0, 0.5, 0.0, 0.0])


def test_edge_share_stays_between_nought_and_one_wherever_the_leaf_lies():
    rng = np.random.default_rng(5)
    x = rng.uniform(-8.0, 134.0, 500).astype(np.float32)
    y = rng.uniform(30.0, 110.0, 500).astype(np.float32)
    crown = (40.0 + 10.0 * np.sin(np.arange(W) / 12.0)).astype(np.float32)
    share = ls.edge_share(x, y, crown)
    assert share.min() >= 0.0 and share.max() <= 1.0
    assert (share == 0.0).any() and (share == 1.0).any() and ((share > 0.0) & (share < 1.0)).any()


def test_edge_tint_scales_with_the_share_and_moves_from_the_summer_tint_to_the_autumn_one():
    share = np.array([0.0, 0.5, 1.0], np.float32)
    summer, autumn = np.array(ls.EDGE_TINT, np.float32) / 255.0
    tint = ls.edge_tint(share, 0.0)
    assert tint.shape == (3, 3)
    assert not tint[0].any()  # no share, no shift
    assert np.allclose(tint, share[:, None] * summer)
    assert np.allclose(ls.edge_tint(share, 1.0), share[:, None] * autumn)
    assert np.allclose(ls.edge_tint(share, 0.5), share[:, None] * (summer + autumn) / 2.0)


def with_alpha(alpha, boost):
    """The entries that `opacity` reads, for leaves of this alpha and boost that wither at 12 s and
    grow back at 19 s."""
    alpha = np.asarray(alpha, np.float32)
    return {
        "alpha": alpha,
        "boost": np.asarray(boost, np.float32),
        "wilts": np.full(len(alpha), 12.0, np.float32),
        "returns": np.full(len(alpha), 19.0, np.float32),
    }


def test_leaves_let_through_less_of_the_background_once_they_turn():
    alpha = np.linspace(0.4, 1.0, 7, dtype=np.float32)
    dots = with_alpha(alpha, np.ones(7))
    every = np.ones(7, bool)
    assert np.allclose(ls.opacity(dots, every, BEFORE_WITHER, 0.0), alpha)
    turned = ls.opacity(dots, every, BEFORE_WITHER, 1.0)
    assert (turned >= alpha).all() and turned.max() <= 1.0
    assert turned[-1] == 1.0  # a solid leaf stays solid
    assert turned[0] < 1.0  # a thin one is not made solid


def test_opacity_takes_the_leaves_it_is_asked_for_and_changes_only_those_with_a_boost():
    dots = with_alpha(np.full(4, 0.5), [1.0, 0.0, 1.0, 0.0])
    unboosted = ls.opacity(dots, np.array([1, 3]), BEFORE_WITHER, 1.0)
    assert np.allclose(unboosted, 0.5)  # no boost, no change
    boosted = 1.0 - 0.5 * (1.0 - ls.AUTUMN_CLEAR)
    assert np.allclose(ls.opacity(dots, np.array([0, 2]), BEFORE_WITHER, 1.0), boosted)
    mask = np.array([True, True, False, False])  # a mask works as well
    assert np.allclose(ls.opacity(dots, mask, BEFORE_WITHER, 1.0), [boosted, 0.5])


def test_the_tails_keep_their_alpha_in_autumn_and_the_other_leaves_show_more(grown, grown_tail):
    dots = grown[0]
    tails, others = grown_tail, ~grown_tail
    for turn in (0.0, 1.0):  # as measured all year
        assert np.allclose(ls.opacity(dots, tails, BEFORE_WITHER, turn), dots["alpha"][tails])
    summer = ls.opacity(dots, others, BEFORE_WITHER, 0.0)
    autumn = ls.opacity(dots, others, BEFORE_WITHER, 1.0)
    assert np.allclose(summer, dots["alpha"][others])
    assert (autumn >= summer).all() and autumn.max() <= 1.0
    assert (autumn > summer).any()  # the thin ones, at the tips of the cluster, show more


def test_a_leaf_that_has_withered_shows_less_of_itself_and_one_grown_back_shows_in_full():
    dots = with_alpha(np.full(2, 0.8), [0.0, 1.0])  # one as measured all year, one that turns
    every = np.ones(2, bool)
    sooner, then, later = (12.0 + k * ls.WILT[0] for k in (-1, 0, 1))  # round its moment, 12
    seen = ls.opacity(dots, every, BEFORE_WITHER, 1.0)
    assert np.allclose(seen, [0.8, 1.0 - 0.2 * (1.0 - ls.AUTUMN_CLEAR)])
    assert np.allclose(ls.opacity(dots, every, sooner, 1.0), seen)  # not yet
    midway = ls.opacity(dots, every, then, 1.0)
    assert (seen * ls.WILT[2] < midway).all() and (midway < seen).all()  # on its way
    assert np.allclose(ls.opacity(dots, every, later, 1.0), seen * ls.WILT[2])  # as far as it goes
    full_leaf = float(warp("leaf", ls.LEAF_LAST))  # long after the leaves have come back
    assert np.allclose(ls.opacity(dots, every, full_leaf, 1.0), seen)  # in spring, none withers


def test_a_leaf_that_has_just_grown_back_fades_in_as_it_ripens_to_full_cover():
    dots = with_alpha(np.full(3, 0.8), [0.0, 1.0, 1.0])
    every = np.ones(3, bool)
    returns = float(dots["returns"][0])
    seen = ls.opacity(dots, every, returns + 5.0, 1.0)  # fully back
    first, later = (ls.opacity(dots, every, returns + wait, 1.0) for wait in (0.0, 0.2))
    assert np.allclose(first, 0.0)  # at the second it returns, there is nothing yet
    assert (0.0 < later).all() and (later < seen).all()  # and it fades in
    assert np.allclose(ls.opacity(dots, every, returns - 0.5, 1.0), 0.0)  # it is not there before


def test_by_the_end_of_the_ripening_every_leaf_has_its_own_colour_whatever_its_age():
    leaf = np.array([[0.2, 0.35, 0.15]] * 4, np.float32)
    ages = np.array([0.0, 0.5, 1.5, 4.0])  # born at various times
    returns = (FINISH[1] - ages).astype(np.float32)
    dots = coloured(4, returns=returns)
    colour = ls.aged_colour(leaf, dots, np.ones(4, bool), FINISH[1], 1.0)
    assert np.allclose(colour, leaf, atol=1e-6)


def three_leaves():
    """Three leaves that fall at 12, 13 and 14 seconds and come back at 19, 19.5 and 20."""
    return {
        "falls": np.array([12.0, 13.0, 14.0], np.float32),
        "returns": np.array([19.0, 19.5, 20.0], np.float32),
    }


def test_in_autumn_a_leaf_is_on_until_the_second_it_falls():
    dots = three_leaves()
    assert ls.leaves_on(dots, 0.0).all()
    assert ls.leaves_on(dots, 12.5).tolist() == [False, True, True]
    assert ls.leaves_on(dots, 13.5).tolist() == [False, False, True]
    assert not ls.leaves_on(dots, 14.5).any()


def test_in_spring_a_leaf_is_on_from_the_second_it_returns():
    dots = three_leaves()
    assert not ls.leaves_on(dots, 18.5).any()
    assert ls.leaves_on(dots, 19.25).tolist() == [True, False, False]
    assert ls.leaves_on(dots, 19.75).tolist() == [True, True, False]
    assert ls.leaves_on(dots, 20.5).all()


def test_once_the_second_passes_the_start_of_spring_only_a_leafs_return_puts_it_on():
    dots = {"falls": np.array([18.0], np.float32), "returns": np.array([19.0], np.float32)}
    assert ls.leaves_on(dots, ls.SPRING_FROM - 0.5).all()  # until then it is on until it falls
    assert not ls.leaves_on(dots, ls.SPRING_FROM + 0.5).any()  # after that, only its return counts


def test_every_leaf_is_on_at_the_start_of_the_loop_and_again_at_its_very_end(grown):
    dots = grown[0]
    for second in (0.0, float(warp("leaf", ls.LEAF_LAST)), ls.YEAR):
        assert ls.leaves_on(dots, second).all()


def test_the_strands_are_bare_through_the_winter_between_the_last_fall_and_the_first_return(grown):
    dots = grown[0]
    last_fall, first_return = dots["falls"].max(), dots["returns"].min()
    assert last_fall < ls.SPRING_FROM < first_return
    after_the_fall, before_the_return = last_fall + 0.01, first_return - 0.01
    for second in (after_the_fall, ls.SPRING_FROM - 0.5, ls.SPRING_FROM + 0.5, before_the_return):
        assert not ls.leaves_on(dots, second).any()


def test_the_share_of_leaves_on_falls_from_all_to_none_through_autumn_and_never_rises(grown):
    seconds = np.linspace(0.0, ls.SPRING_FROM, 120)
    share = np.array([ls.leaves_on(grown[0], second).mean() for second in seconds])
    assert share[0] == 1.0 and share[-1] == 0.0
    assert (np.diff(share) <= 0.0).all()


def test_the_share_of_leaves_on_rises_from_none_to_all_through_spring_and_never_falls(grown):
    seconds = np.linspace(ls.SPRING_FROM + 0.01, ls.YEAR, 120)
    share = np.array([ls.leaves_on(grown[0], second).mean() for second in seconds])
    assert share[0] == 0.0 and share[-1] == 1.0
    assert (np.diff(share) >= 0.0).all()


def test_a_leaf_withers_from_fresh_to_tan_over_the_wilt_time_round_its_moment():
    dots, on = {"wilts": np.full(1, 12.0, np.float32)}, np.ones(1, bool)
    seconds = 12.0 + np.linspace(-ls.WILT[0], ls.WILT[0], 81)  # from well before to well after
    wilt = np.array([ls.withering(dots, on, second)[0] for second in seconds])
    assert wilt[0] == 0.0 and wilt[-1] == 1.0
    assert wilt[40] == pytest.approx(0.5)  # half way at its moment
    assert (np.diff(wilt) >= 0.0).all()  # and never back
    assert np.diff(wilt).max() < 0.05  # smoothly: no step along the way


def test_each_leaf_withers_at_its_own_moment():
    dots = {"wilts": np.array([10.0, 12.0, 14.0], np.float32)}
    wilt = ls.withering(dots, np.ones(3, bool), 12.0)
    assert np.allclose(wilt, [1.0, 0.5, 0.0])  # tan already, half way, not yet


def test_withering_gives_one_number_for_each_leaf_that_is_on_and_none_of_it_in_spring():
    dots = {"wilts": np.array([10.0, 11.0, 12.0], np.float32)}
    on = np.array([True, False, True])
    assert ls.withering(dots, on, 11.5).shape == (2,)
    spring = ls.withering(dots, on, ls.SPRING_FROM + 0.5)
    assert spring.shape == (2,) and not spring.any()  # the leaves that grow back are not withered


def test_withering_counts_the_leaves_picked_by_indices_as_it_does_those_picked_by_a_mask():
    dots = {"wilts": np.array([10.0, 11.0, 12.0, 13.0], np.float32)}
    mask, indices = np.array([False, True, False, True]), np.array([1, 3])
    for second in (11.5, ls.SPRING_FROM + 0.5):  # in autumn, and in spring
        assert ls.withering(dots, indices, second).shape == (2,)
        assert np.array_equal(ls.withering(dots, indices, second), ls.withering(dots, mask, second))


def test_no_leaf_has_begun_to_wither_before_the_first_moment_and_all_are_tan_after_the_last(grown):
    dots = grown[0]
    every = np.ones(len(dots["x"]), bool)
    first, last = dots["wilts"].min() - ls.WILT[0], dots["wilts"].max() + ls.WILT[0]
    assert last < ls.SPRING_FROM
    assert not ls.withering(dots, every, first).any()
    assert (ls.withering(dots, every, last) == 1.0).all()


def falling_leaves(count=100):
    """Leaves that fall one after another from the 12th second to the 16th, and come back one
    after another from the 19th second to the 20.9th."""
    return {
        "falls": np.linspace(12.0, 16.0, count, dtype=np.float32),
        "returns": np.linspace(19.0, 20.9, count, dtype=np.float32),
    }


def when_gone(dots, share):
    """The second of autumn at which `share` of the leaves have fallen."""
    return float(np.quantile(dots["falls"], share))


def test_bare_strands_show_only_once_the_leaves_thin():
    dots = falling_leaves()
    few, most = ls.BARE_SHOWS
    assert ls.bare_shown(dots, BEFORE_WITHER) == 0.0  # in full leaf, none shows
    assert ls.bare_shown(dots, when_gone(dots, few / 2.0)) == 0.0  # a few gone: still hidden
    assert ls.bare_shown(dots, when_gone(dots, (1.0 + most) / 2.0)) == 1.0  # nearly all: plain
    seconds = np.linspace(11.0, 17.0, 200)
    shown = np.array([ls.bare_shown(dots, second) for second in seconds])
    assert (np.diff(shown) >= 0.0).all()  # they only show more as more leaves go
    assert ((shown > 0.0) & (shown < 1.0)).any()  # and in between they show in part


def test_bare_strands_hide_as_the_new_leaves_come_in_spring():
    dots = falling_leaves()
    assert ls.bare_shown(dots, ls.SPRING_FROM + 1.0) == 1.0  # winter: every leaf is gone
    assert ls.bare_shown(dots, ls.YEAR) == 0.0  # the end of the loop: in full leaf again
    seconds = np.linspace(ls.SPRING_FROM + 0.01, ls.YEAR, 200)
    shown = np.array([ls.bare_shown(dots, second) for second in seconds])
    assert shown[0] == 1.0 and shown[-1] == 0.0
    assert (np.diff(shown) <= 0.0).all()  # they hide more as more leaves come
    assert 0.0 < ls.bare_shown(dots, float(np.median(dots["returns"]))) < 1.0


def test_the_bare_strands_show_as_much_while_the_leaves_return_as_while_they_fall():
    dots = falling_leaves()
    for gone in (0.3, 0.5, 0.7):  # the same share of the leaves gone, going or coming
        falling = ls.bare_shown(dots, when_gone(dots, gone))
        returning = ls.bare_shown(dots, float(np.quantile(dots["returns"], 1.0 - gone)))
        assert returning == pytest.approx(falling, abs=0.03)
        assert 0.0 < falling < 1.0


def test_the_bare_strands_show_through_the_year_as_the_grown_leaves_come_and_go(grown):
    dots = grown[0]
    assert ls.bare_shown(dots, 0.0) == 0.0  # in full leaf
    assert 0.0 < ls.bare_shown(dots, float(np.median(dots["falls"]))) < 1.0  # half of them gone
    assert ls.bare_shown(dots, ls.SPRING_FROM) == 1.0  # bare through the winter
    assert ls.bare_shown(dots, ls.YEAR) == 0.0  # in full leaf again as the loop ends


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
    swinging = np.flatnonzero(strands.swing == strands.swing.max())
    k = max(swinging, key=lambda a: curtain["y"][curtain["which"] == a].max())  # reaches lowest
    assert strands.swing[k] > 1.0 and strands.tail[k]
    mine = curtain["which"] == k
    near_skirt = curtain["gain"][mine & (curtain["y"] <= ls.SKIRT_ROW + 3)]
    far_below = curtain["gain"][mine & (curtain["y"] >= ls.SKIRT_ROW + 10)]
    assert near_skirt.mean() < far_below.mean()
    assert far_below.max() <= strands.swing[k] + 1e-6
    assert far_below.max() > 1.0 + 0.5 * (strands.swing[k] - 1.0)
    assert curtain["gain"][mine].min() >= 1.0 - 1e-6


def test_a_tails_leaves_swing_as_the_tails_about_them_do_eased_in_below_the_skirt(
    strands, curtain, skirt_ends
):
    anchors = anchors_of(strands)
    tail, gain = curtain["tail"], curtain["gain"]
    drift = np.interp(curtain["x"][tail], strands.x0[anchors], strands.swing[anchors])
    below = (curtain["y"] - skirt_ends)[tail]  # rows below the skirt's edge, in its own column
    ease = np.clip(below / ls.SWAY_EASE, 0.0, 1.0)
    assert (below >= 1).all()  # none lies in the skirt's last row, where the gain would be 1
    assert np.allclose(gain[tail], 1.0 + (drift - 1.0) * ease)
    assert (gain[tail][drift == 1.0] == 1.0).all()  # tails that swing as the skirt does, do
    full = below >= ls.SWAY_EASE
    assert (full & (drift > 1.0)).any()
    assert np.allclose(gain[tail][full], drift[full])  # SWAY_EASE rows down it swings in full
    assert (gain[~tail] == 1.0).all()  # the skirt and its cores swing as one


def test_between_two_tails_that_swing_differently_the_leaves_swing_in_between_without_a_jump(
    strands, curtain, skirt_ends
):
    swings = strands.swing[anchors_of(strands)]
    tail = curtain["tail"]
    full = (curtain["y"] - skirt_ends)[tail] >= ls.SWAY_EASE  # the leaves that swing in full
    x, gain = curtain["x"][tail][full], curtain["gain"][tail][full]
    columns = np.unique(x)
    by_column = np.array([gain[x == column][0] for column in columns])
    assert len(np.unique(np.round(gain, 6))) > len(np.unique(swings))  # not only the tails' own
    assert swings.min() - 1e-6 <= gain.min() and gain.max() <= swings.max() + 1e-6
    steps = np.abs(np.diff(by_column))[np.diff(columns) == 1]  # from one column to the next
    assert len(steps) > 0
    assert steps.max() < 0.5 * (swings.max() - swings.min())  # never a jump to the other's swing
