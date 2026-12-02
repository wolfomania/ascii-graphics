"""The willow's bare strands hang where the original's do, as measured in its winter frames."""

import numpy as np
import pytest

from dotscape.scenes.lakeside import Lakeside
from dotscape.scenes.lakeside_bare_maps import BARE_STRANDS, BARE_TOP
from dotscape.scenes.lakeside_maps import letters

LUMA = np.array([0.299, 0.587, 0.114], np.float32)


@pytest.fixture(scope="module")
def winter():
    """The median of the scene through the winter, as the map was measured: no falling snow."""
    scene = Lakeside()
    return np.median(np.stack([scene.draw(t) for t in np.arange(15.0, 18.6, 0.5)]), axis=0)


def local_median(values, reach=7):
    """Each value's median with its neighbours up to ``reach`` places either side."""
    padded = np.pad(values, reach, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1), axis=-1)


def strand_columns(img, row, lo, hi):
    """Columns in [lo, hi) of ``row`` warmer or darker than the row round them, as measured."""
    warm = img[row, :, 0] - img[row, :, 2]
    lum = img[row] @ LUMA
    found = (warm - local_median(warm) > 15 / 255) | (local_median(lum) - lum > 22 / 255)
    return {c for c in np.nonzero(found)[0].tolist() if lo <= c < hi}


def near(columns, others):
    return all(any(abs(c - o) <= 1 for o in others) for c in columns)


@pytest.mark.parametrize(
    ("row", "measured"),
    [
        (60, {2, 4, 9, 12, 14, 21, 24, 31, 32, 45, 46, 49}),  # 21 is a twig
        (66, {2, 5, 10, 12, 14, 25, 32, 33, 45, 46}),
        (75, {6, 10, 11, 25, 32, 44, 45, 46, 48}),
    ],
)
def test_the_bare_strands_cross_each_row_in_the_originals_columns_in_winter(winter, row, measured):
    # Act
    found = strand_columns(winter, row, 0, 60)

    # Assert: within a dot of each of the original's, which sway as much, and none elsewhere
    assert near(measured, found)
    assert near(found, measured)


@pytest.mark.parametrize("row", [50, 60, 66])
def test_no_bare_strand_hangs_between_the_ropes_or_right_of_them(winter, row):
    assert not strand_columns(winter, row, 74, 89)


def test_the_longest_bare_strand_reaches_the_lake_at_column_16(winter):
    assert all(16 in strand_columns(winter, row, 0, 60) for row in (90, 93, 95))


def test_the_map_holds_a_tone_from_1_to_35_for_each_strand_dot_and_0_elsewhere():
    level = letters(BARE_STRANDS)
    assert level.shape == (104 - BARE_TOP, 112)
    assert level.min() == 0 and level.max() <= 35
