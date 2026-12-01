"""The measured meadow maps: rows of digits, one digit per patch of dots."""

import numpy as np
import pytest

from dotscape.scenes.lakeside_maps import DRIFT_LEVELS, SHADE_ORDER, digits


def test_digits_reads_each_row_into_a_float32_table():
    table = digits(("012", "789"))
    assert table.dtype == np.float32
    assert table.tolist() == [[0.0, 1.0, 2.0], [7.0, 8.0, 9.0]]


@pytest.mark.parametrize("rows", [("012", "78"), ("01a",), ()])
def test_digits_refuses_ragged_rows_letters_and_empty_maps(rows):
    with pytest.raises(ValueError):
        digits(rows)


@pytest.mark.parametrize(("rows", "shape"), [(SHADE_ORDER, (11, 30)), (DRIFT_LEVELS, (10, 27))])
def test_the_meadow_maps_are_whole_tables(rows, shape):
    assert digits(rows).shape == shape


def test_the_drifts_lie_bluer_toward_the_bottom_right_as_measured():
    table = digits(DRIFT_LEVELS)
    assert table[:5].mean() > table[5:].mean()
    assert table[6:, 18:].mean() < table[6:, :9].mean()
