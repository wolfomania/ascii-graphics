"""The thaw on the meadow, in the whole frame: when the snow settles and goes, where it goes first,
and how the shade grows back once the willow's leaves are out.

Pixel colours are deliberately not checked: the picture is still being tuned.
"""

import numpy as np
import pytest

from dotscape.scenes.lakeside_spring_ground import MELT

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
MIDDLE = sum(MELT) / 2  # the second at which half of the meadow has melted


def snow_share(lakeside, t):
    """Share of the meadow drawn white at ``t``: bright, and no warmer than the snow."""
    img = lakeside.draw(t)
    white = (img @ LUMA > 165 / 255) & (img[..., 2] >= img[..., 0] - 4 / 255)
    meadow = lakeside.land.copy()
    meadow[:122] = False
    return float(white[meadow].mean())


def deep_shade(lakeside, t):
    """Share of the open meadow, without the caption's corner, that is in deep shade at ``t``."""
    y, x = np.mgrid[0:162, 0:135]
    meadow = lakeside.land & (y >= 122) & (x < 112) & ~((y >= 149) & (x <= 94))
    return float((lakeside.draw(t) @ LUMA < 80 / 255)[meadow].mean())


@pytest.mark.parametrize(
    ("t", "low", "high"),
    [
        (14.0, 0.0, 0.25),
        (14.5, 0.4, 0.75),
        (15.1, 0.97, 1.0),
        (19.6, 0.9, 1.0),
        (MIDDLE, 0.35, 0.65),
        (MELT[1], 0.0, 0.08),
    ],
)
def test_snow_settles_as_measured_and_melts_across_the_thaw_window(lakeside, t, low, high):
    # half the meadow is white at 14.5 s, and half has melted half way through the thaw
    assert low <= snow_share(lakeside, t) <= high


@pytest.mark.parametrize("t", [12.9, 27.95, 0.5, 8.0])
def test_the_meadow_has_no_snow_outside_winter(lakeside, t):
    # 27.95 s: the thaw is long over, and the white flowers that came with it have closed
    assert snow_share(lakeside, t) == 0.0


def test_snow_melts_first_along_the_water_at_the_top_of_the_meadow(lakeside):
    # a third of the way through the thaw: the strip by the shore is bare, the foot still white
    cover = lakeside.grass.snow_cover(MELT[0] + (MELT[1] - MELT[0]) / 3)
    top, bottom = cover[121:136, 25:50], cover[146:162, 0:15]
    assert top.mean() < bottom.mean() - 0.3


def test_the_shade_grows_back_under_the_spring_leaves_as_they_come_out(lakeside):
    # Act: the meadow's share in deep shade before the shade returns, while it does, and after
    before, during, after = (deep_shade(lakeside, t) for t in (24.0, 26.0, 27.9))

    # Assert: with no snow left to brighten it, the shade fills about half of the meadow, where
    # the old thaw's targets were 0.32 and 0.46 with snow still lying
    assert before < 0.05
    assert 0.15 < during < 0.45
    assert 0.45 < after < 0.75
