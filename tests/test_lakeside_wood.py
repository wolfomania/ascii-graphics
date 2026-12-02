"""The willow's wood: Bézier strokes, the branch tables, and the light on branches and bark."""

import re

import numpy as np
import pytest

from dotscape.cells import capsules
from dotscape.scenes.lakeside import LOWER, ROOTS, UPPER
from dotscape.scenes.lakeside_wood import (
    FINE_TWIGS,
    FRONT_WOOD,
    LIMBS,
    TWIGS,
    bark_light,
    bezier,
    fine_twigs,
    front_wood,
    paint,
    stroke,
    wood_alpha,
    wood_light,
)

H, W = 162, 135
Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
HUMP = ((0, 0), (0, 3), (3, 3), (3, 0))  # a cubic that rises and falls again
LINE = ((10, 20), (20, 20), (30, 20), (40, 20))  # four evenly spaced points: a straight line


# ---- bezier ------------------------------------------------------------------------------
def test_bezier_starts_at_the_first_point_and_ends_at_the_last():
    # Arrange
    u = np.array([0.0, 1.0])

    # Act
    ends = bezier(HUMP, u)

    # Assert
    assert np.allclose(ends, [(0, 0), (3, 0)])


def test_bezier_passes_the_expected_point_halfway():
    # Arrange: at u = 1/2 the weights are 1/8, 3/8, 3/8, 1/8
    expected = (0 + 0 + 3 * 3 + 3) / 8, (0 + 3 * 3 + 3 * 3 + 0) / 8

    # Act
    middle = bezier(HUMP, np.array([0.5]))[0]

    # Assert
    assert np.allclose(middle, expected)


def test_bezier_with_evenly_spaced_points_runs_along_a_straight_line_at_a_steady_pace():
    # Arrange
    u = np.linspace(0.0, 1.0, 7)

    # Act
    points = bezier(LINE, u)

    # Assert
    assert np.allclose(points[:, 1], 20.0)
    assert np.allclose(np.diff(points[:, 0]), 30.0 / 6)


# ---- stroke ------------------------------------------------------------------------------
def test_stroke_returns_float32_coverage_between_zero_and_one():
    # Act
    cover = stroke(X, Y, HUMP, 1.0, 0.3)

    # Assert
    assert cover.shape == X.shape and cover.dtype == np.float32
    assert cover.min() >= 0.0 and cover.max() <= 1.0


def test_stroke_covers_the_same_dots_as_a_capsule_along_a_straight_line():
    # Arrange: a straight stroke narrowing from half thickness 2.4 to 0.8
    (x0, y0), *_, (x1, y1) = LINE
    expected = capsules(X, Y, [(x0, y0, 2.4), (x1, y1, 0.8)]) > 0.5

    # Act
    covered = stroke(X, Y, LINE, 2.4, 0.8) > 0.5

    # Assert
    assert covered.sum() > 100
    assert (covered != expected).sum() <= 2  # a dot exactly on the edge may fall either way


def test_stroke_is_as_thick_as_asked_across_its_middle():
    # Arrange: half thickness 1.5 on a row centre covers that row and one on each side
    points = ((10, 20), (20, 20), (30, 20), (40, 20))

    # Act
    cover = stroke(X, Y, points, 1.5, 1.5)

    # Assert
    column = cover[:, 25]
    assert np.all(column[19:22] == 1.0)
    assert column[18] == 0.0 and column[22] == 0.0


def test_stroke_narrows_from_its_base_to_its_tip():
    # Act
    cover = stroke(X, Y, LINE, 3.0, 0.5)

    # Assert
    assert cover[:, 12].sum() > cover[:, 25].sum() > cover[:, 38].sum()


def test_stroke_merges_into_the_array_it_is_given_by_taking_the_larger_coverage():
    # Arrange
    other = ((10, 30), (20, 30), (30, 30), (40, 30))
    first = stroke(X, Y, LINE, 1.0, 1.0)
    second = stroke(X, Y, other, 1.0, 1.0)
    canvas = first.copy()

    # Act
    merged = stroke(X, Y, other, 1.0, 1.0, out=canvas)

    # Assert
    assert merged is canvas
    assert np.array_equal(merged, np.maximum(first, second))


def test_stroke_off_the_canvas_leaves_it_empty():
    # Arrange
    far = ((-60, -60), (-50, -60), (-40, -60), (-30, -60))

    # Act
    cover = stroke(X, Y, far, 2.0, 2.0)

    # Assert
    assert not cover.any()


def test_stroke_touching_the_canvas_edge_is_clipped_not_wrapped():
    # Arrange
    edge = ((-5, 50), (0, 50), (5, 50), (10, 50))

    # Act
    cover = stroke(X, Y, edge, 1.0, 1.0)

    # Assert
    assert cover[50, 0] == 1.0
    assert not cover[:, W - 10 :].any()


def test_stroke_records_its_half_thickness_at_the_dots_it_covers():
    # Arrange
    width = np.zeros(X.shape, np.float32)

    # Act
    stroke(X, Y, LINE, 2.0, 2.0, width=width)

    # Assert
    assert width[20, 25] == pytest.approx(2.0)
    assert width[30, 25] == 0.0


def test_paint_keeps_the_thicker_half_thickness_where_strokes_cross():
    # Arrange: a thick line along row 20 and a thin one down column 25
    down = ((25, 5), (25, 15), (25, 25), (25, 35))
    width = np.zeros(X.shape, np.float32)

    # Act
    paint(X, Y, ((LINE, 2.0, 2.0), (down, 0.5, 0.5)), width=width)

    # Assert
    assert width[20, 25] == pytest.approx(2.0)
    assert width[8, 25] == pytest.approx(0.5)


def test_paint_is_the_strongest_of_its_strokes_at_every_dot():
    # Arrange
    branches = ((HUMP, 1.0, 1.0), (LINE, 2.0, 2.0))
    expected = np.maximum(stroke(X, Y, *branches[0]), stroke(X, Y, *branches[1]))

    # Act
    painted = paint(X, Y, branches)

    # Assert
    assert np.array_equal(painted, expected)


# ---- the branch tables -------------------------------------------------------------------
@pytest.mark.parametrize("table", [LIMBS, TWIGS], ids=["limbs", "twigs"])
def test_every_branch_is_four_control_points_and_two_thicknesses(table):
    for points, base, tip in table:
        assert len(points) == 4
        assert all(len(p) == 2 for p in points)
        assert base >= 0 and tip >= 0


def test_the_branches_stay_in_the_upper_left_where_the_willow_leans_over_the_lake():
    for points, *_ in LIMBS + TWIGS:
        xs, ys = zip(*points, strict=True)
        assert -2 <= min(xs) and max(xs) <= 125
        assert -2 <= min(ys) and max(ys) <= 70


def test_limbs_are_at_least_three_dots_thick_somewhere_and_twigs_never_are():
    # Act
    limbs = [max(base, tip) for _, base, tip in LIMBS]
    twigs = [max(base, tip) for _, base, tip in TWIGS]

    # Assert
    assert min(limbs) >= 1.3
    assert max(twigs) < 1.3


# ---- the scene's wood --------------------------------------------------------------------
def test_scene_limbs_and_twigs_are_float32_coverage_between_zero_and_one(lakeside):
    for field in (lakeside.limbs, lakeside.twigs):
        assert field.shape == (H, W) and field.dtype == np.float32
        assert field.min() >= 0.0 and field.max() <= 1.0
        assert field.any()


def test_scene_wood_stops_at_the_trunk_so_that_the_rim_hides_where_limbs_join_it(lakeside):
    assert not lakeside.limbs[lakeside.trunk].any()
    assert not lakeside.twigs[lakeside.trunk].any()


@pytest.mark.parametrize("name", ["UPPER", "LOWER"])
def test_limb_centre_lines_run_through_the_limbs_that_are_drawn(lakeside, name):
    # Arrange: the strands hang from these lines, so they must lie on the wood
    line = {"UPPER": UPPER, "LOWER": LOWER}[name]
    wood = np.maximum(lakeside.limbs, lakeside.twigs)
    seen = [(x, y) for x, y, _ in line if 3 <= x <= 112]

    # Act
    off = [(x, y) for x, y in seen if wood[round(y) - 1 : round(y) + 2, x].max() <= 0.5]

    # Assert
    assert len(seen) > 15
    assert off == []


# ---- branches in front of the leaves ------------------------------------------------------
def test_front_wood_marks_exactly_the_dots_of_its_runs():
    mask = front_wood(H, W, ((3, 4, 6), (10, 0, 0)))
    assert mask.dtype == bool and mask.shape == (H, W)
    assert mask.sum() == 4
    assert mask[3, 4:7].all() and mask[10, 0]


def test_front_wood_runs_lie_on_the_branches_and_off_the_trunk(lakeside):
    mask = front_wood(H, W)
    assert all(first <= last for _, first, last in FRONT_WOOD)
    assert mask.sum() > 150
    assert (lakeside.wood_mix[mask] > 0.2).all()
    assert not (mask & lakeside.trunk).any()


def woody(colour):
    """Dark and no greener than dark olive, as wood is and no leaf of the crown."""
    r, g, b = colour * 255
    return (colour @ LUMA) * 255 < 90 and g - r < 14


@pytest.mark.parametrize("t", [2.0, 8.0])
def test_the_low_limb_shows_in_front_of_the_leaves_as_in_the_original(lakeside, t):
    # Arrange: dots on the low limb by the right rope and where it meets the trunk
    img = lakeside.draw(t)

    # Act
    seen = [woody(img[y, x]) for y, x in ((38, 93), (43, 100), (51, 113))]

    # Assert: the original shows wood there in nearly every summer and autumn frame
    assert all(seen)


def test_branches_show_in_front_only_where_they_were_measured(lakeside):
    # the leaves still hide the low limb further left, as in the original
    img = lakeside.draw(2.0)
    assert not woody(img[34, 30]) and not woody(img[32, 50])


LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def run_middles(mask, shortest, longest):
    """The middle dot of each vertical run of ``mask`` from ``shortest`` to ``longest`` long."""
    out = np.zeros(mask.shape, bool)
    for col in range(mask.shape[1]):
        steps = np.diff(np.concatenate(([0], mask[:, col].astype(int), [0])))
        for top, end in zip(np.nonzero(steps == 1)[0], np.nonzero(steps == -1)[0], strict=True):
            if shortest <= end - top <= longest:
                out[(top + end) // 2, col] = True
    return out


def test_in_winter_thin_limbs_show_paler_than_thick_ones(lakeside):
    # Arrange: the middles of limbs three dots thick, and of limbs six or more
    img = lakeside.draw(16.5) @ LUMA
    limbs = lakeside.limbs > 0.5

    # Act
    thin, thick = run_middles(limbs, 3, 3), run_middles(limbs, 6, 99)

    # Assert: in the original they differ by about 30 grey levels
    assert np.median(img[thin]) > np.median(img[thick]) + 12 / 255


def test_in_winter_snow_lies_only_faintly_along_the_limbs(lakeside):
    # Arrange: the dots above the limbs, and the open sky three dots above them
    img = lakeside.draw(16.5) @ LUMA
    cap = lakeside.snow_cap > 0.5
    cap[:3] = False
    cap[3:] &= np.maximum(lakeside.limbs, lakeside.twigs)[:-3] == 0
    cap &= ~lakeside.trunk
    rows, cols = np.nonzero(cap)

    # Assert
    assert np.median(img[rows, cols] - img[rows - 3, cols]) < 12 / 255


def test_snow_cap_lies_only_along_the_limbs(lakeside):
    # Arrange: a dot may carry snow if it touches a limb dot directly below it
    below = np.zeros_like(lakeside.limbs)
    below[:-1] = lakeside.limbs[1:]

    # Assert
    assert lakeside.snow_cap.max() > 0.5
    assert not lakeside.snow_cap[below == 0].any()


def test_scene_trunk_starts_where_it_was_measured(lakeside):
    # Arrange
    first_column = lakeside.trunk.argmax(axis=1)

    # Assert: left edge at the top, at the foot of the trunk, and none below the roots
    assert first_column[0] == 119
    assert first_column[60] == 116
    assert first_column[ROOTS - 1] == 110
    assert not lakeside.trunk[ROOTS:].any()


def test_scene_meadow_tufts_creep_over_the_foot_of_the_trunk_more_the_lower_down(lakeside):
    # Arrange
    foot = lakeside.foot
    per_row = foot.sum(axis=1)

    # Assert: only trunk dots, only in the last few rows above the roots, thickest at the bottom
    assert foot.dtype == bool and foot.any()
    assert not (foot & ~lakeside.trunk).any()
    assert not foot[: ROOTS - 4].any()
    assert per_row[ROOTS - 1] > per_row[ROOTS - 3] >= per_row[ROOTS - 4]


def test_meadow_shows_through_where_a_tuft_covers_the_trunk(lakeside):
    # Arrange: a flat green meadow under the trunk
    ground = np.full((H, W, 3), (0.2, 0.5, 0.1), np.float32)

    # Act
    lakeside.draw(3.3)  # sets the weights of the seasons
    img = lakeside.tree(ground.copy(), 3.3)
    rows, cols = np.nonzero(lakeside.foot)

    # Assert: the tufts are the colour of the ground, the rest of the foot is bark
    assert np.allclose(img[rows, cols], ground[rows, cols])
    assert not np.allclose(img[ROOTS - 6, 124], ground[ROOTS - 6, 124])


# ---- light on the wood -------------------------------------------------------------------
def test_wood_alpha_leaves_thick_limbs_solid_and_lets_the_sky_through_thin_twigs():
    # Arrange: a 5-dot-thick bar, a one-dot twig and a lone dot, with their half thicknesses
    wood, width = np.zeros((20, 20), np.float32), np.zeros((20, 20), np.float32)
    wood[2:7, 2:18], width[2:7, 2:18] = 1.0, 2.6
    wood[10, 2:18], width[10, 2:18] = 1.0, 0.3
    wood[15, 10], width[15, 10] = 1.0, 0.3

    # Act
    alpha = wood_alpha(wood, width)

    # Assert
    assert alpha[4, 8] == pytest.approx(1.0)
    assert 0.7 < alpha[10, 8] < 0.8
    assert alpha[15, 10] < alpha[10, 8]
    assert alpha[2, 8] < alpha[4, 8]
    assert alpha[0, 0] == 0.0


def test_wood_light_brightens_the_upper_edge_and_darkens_the_underside():
    # Arrange: a horizontal bar with no grain
    wood = np.zeros((12, 12), np.float32)
    wood[4:8] = 1.0
    grain = np.full(wood.shape, 0.5, np.float32)

    # Act
    light = wood_light(wood, grain)

    # Assert
    assert light[4, 6] > light[5, 6] > light[7, 6]
    assert light[5, 6] == pytest.approx(1.0)


def test_wood_light_is_a_little_uneven_along_the_length_where_the_grain_is():
    # Arrange
    wood = np.ones((6, 6), np.float32)
    grain = np.linspace(0.0, 1.0, 36, dtype=np.float32).reshape(6, 6)

    # Act
    light = wood_light(wood, grain)

    # Assert
    assert light[3, 0] < light[3, 5]


# ---- bark --------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def bark():
    edge = np.full(H, 119.0, np.float32)
    return bark_light(X, Y, edge, seed=3), edge


def test_bark_light_is_float32_between_black_and_white(bark):
    lit, _ = bark
    assert lit.shape == (H, W) and lit.dtype == np.float32
    assert lit.min() >= 0.0 and lit.max() <= 1.0


def test_bark_is_lightest_on_the_rim_and_darkest_in_the_middle_of_the_trunk(bark):
    # Arrange
    lit, edge = bark
    rows = slice(0, 128)

    # Act
    rim = lit[rows, 119].mean()
    side = lit[rows, 121:124].mean()
    middle = lit[rows, 130:134].mean()

    # Assert
    assert rim > side > middle


def test_bark_has_streaks_running_down_the_trunk_not_across_it(bark):
    # Arrange: neighbouring rows of one column agree more than neighbouring columns of one row
    lit, _ = bark
    patch = lit[40:100, 122:134]

    # Act
    down = np.corrcoef(patch[:-1].ravel(), patch[1:].ravel())[0, 1]
    across = np.corrcoef(patch[:, :-1].ravel(), patch[:, 1:].ravel())[0, 1]

    # Assert
    assert down > across


def test_bark_light_is_the_same_every_time_and_depends_on_the_seed():
    # Arrange
    edge = np.full(H, 119.0, np.float32)

    # Act
    a = bark_light(X, Y, edge, 3)
    b = bark_light(X, Y, edge, 3)
    c = bark_light(X, Y, edge, 4)

    # Assert
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_scene_bark_is_a_colour_for_every_dot_of_the_trunk(lakeside):
    assert lakeside.bark.shape == (H, W, 3) and lakeside.bark.dtype == np.float32
    assert lakeside.bark.min() >= 0.0 and lakeside.bark.max() <= 1.0


def test_scene_rim_of_the_trunk_is_lighter_than_the_bark_just_inside_it(lakeside):
    # Arrange
    rows = np.arange(40, 110)
    first = lakeside.trunk.argmax(axis=1)[rows]

    # Act
    rim = lakeside.bark[rows, first].mean()
    inside = lakeside.bark[rows, first + 8].mean()

    # Assert
    assert rim > 2 * inside


def test_winter_light_makes_the_wood_lighter_than_it_is_in_summer(lakeside):
    # Arrange: a dot in the middle of a limb, with no snow on it
    solid = (lakeside.wood_mix > 0.99) & (lakeside.snow_cap == 0)
    y, x = np.argwhere(solid)[0]

    def wood_colour(t):
        lakeside.draw(t)  # sets the weights of the seasons
        return lakeside.tree(np.ones((H, W, 3), np.float32), t)[y, x]

    # Act
    summer, winter = wood_colour(3.3), wood_colour(17.0)

    # Assert
    assert winter.mean() > summer.mean()
    assert winter.max() < 0.35


# ---- fine twigs --------------------------------------------------------------------------
def test_fine_twigs_are_rows_of_hex_digits_of_one_length():
    assert {len(row) for row in FINE_TWIGS} == {28}
    assert all(re.fullmatch("[0-9a-f]+", row) for row in FINE_TWIGS)


def test_fine_twigs_read_each_rows_bits_from_the_left():
    # Arrange
    rows = ("8" + "0" * 26 + "1",)

    # Act
    mask = fine_twigs(3, 120, rows)

    # Assert: the top bit is the first column, the bottom bit the 112th
    assert mask.shape == (3, 120)
    assert np.flatnonzero(mask).tolist() == [0, 111]


def test_fine_twigs_lie_in_the_crown_off_its_limbs():
    # Act
    mask = fine_twigs(H, W)

    # Assert: a few hundred dots, in the crown above the strands
    assert 300 < mask.sum() < 450
    assert not mask[36:].any()
    assert not mask[:, 112:].any()
