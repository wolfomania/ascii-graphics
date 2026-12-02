"""The measured meadow maps: rows of digits, one digit per patch of dots."""

import numpy as np
import pytest

from dotscape.scenes.lakeside_maps import (
    CROWN_LIGHT,
    DRIFT_LEVELS,
    LEAVES_FALL,
    LEAVES_RETURN,
    SHADE_ORDER,
    SNOW_ARRIVES,
    SNOW_MELTS,
    SUN_MAP,
    digits,
    letters,
)


def test_digits_reads_each_row_into_a_float32_table():
    table = digits(("012", "789"))
    assert table.dtype == np.float32
    assert table.tolist() == [[0.0, 1.0, 2.0], [7.0, 8.0, 9.0]]


@pytest.mark.parametrize("rows", [("012", "78"), ("01a",), ()])
def test_digits_refuses_ragged_rows_letters_and_empty_maps(rows):
    with pytest.raises(ValueError):
        digits(rows)


@pytest.mark.parametrize(
    ("rows", "shape"),
    [
        (SHADE_ORDER, (11, 30)),
        (DRIFT_LEVELS, (10, 27)),
        (SUN_MAP, (20, 68)),
        (SNOW_ARRIVES, (23, 68)),
        (SNOW_MELTS, (23, 68)),
    ],
)
def test_the_meadow_maps_are_whole_tables(rows, shape):
    assert digits(rows).shape == shape


def test_the_drifts_lie_bluer_toward_the_bottom_right_as_measured():
    table = digits(DRIFT_LEVELS)
    assert table[:5].mean() > table[5:].mean()
    assert table[6:, 18:].mean() < table[6:, :9].mean()


def test_the_sun_lies_on_the_left_of_the_meadow_and_the_shade_under_the_tree():
    table = digits(SUN_MAP)
    assert table[:10, :20].mean() > 7  # open meadow, left of the tree's shadow
    assert table[:10, 28:46].mean() < 3  # under the crown


def test_letters_reads_rows_of_base_62_letters_into_a_float32_table():
    table = letters(("0aZ", "9zA"))
    assert table.dtype == np.float32
    assert table.tolist() == [[0.0, 10.0, 61.0], [9.0, 35.0, 36.0]]


@pytest.mark.parametrize("rows", [("0a", "0"), ("0-",), ("0 ",), ("0é",), ()])
def test_letters_refuses_ragged_rows_signs_spaces_accents_and_empty_maps(rows):
    with pytest.raises(ValueError):
        letters(rows)


def test_the_crown_light_holds_a_letter_for_every_dot_of_the_crown():
    assert letters(CROWN_LIGHT).shape == (48, 135)


def test_the_crown_is_lit_round_its_sky_holes_and_dark_over_the_trunk():
    table = letters(CROWN_LIGHT) / 35
    assert table[8:22, 18:36].mean() > 0.6  # round the sky holes, left of centre: 0.71
    assert table[18:30, 55:75].mean() < 0.5  # the band of shade in the middle: 0.41
    assert table[5:20, 95:110].mean() < 0.3  # over the trunk: 0.19


def test_the_leaf_fall_holds_a_letter_for_every_dot_of_the_crown():
    assert letters(LEAVES_FALL).shape == (48, 135)


def test_the_crown_drops_its_leaves_all_over_at_once_not_side_by_side():
    tenths = letters(LEAVES_FALL)
    thirds = [tenths[:30, a:b].mean() for a, b in ((0, 40), (40, 80), (80, 112))]
    assert max(thirds) - min(thirds) < 5  # 28.1, 31.7 and 29.5 tenths after the first leaf


def test_the_leaf_return_holds_a_letter_for_every_dot_of_the_crown():
    assert letters(LEAVES_RETURN).shape == (48, 135)
