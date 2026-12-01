import numpy as np
import pytest

from dotscape.seasons import LOOP, NAMES, T_SEASON, Year, current, weights


@pytest.mark.parametrize("t", np.linspace(0, 2 * LOOP, 97))
def test_weights_sum_to_one(t):
    assert weights(t).sum() == pytest.approx(1.0)


def test_each_season_is_dominant_in_its_slot():
    for k, name in enumerate(NAMES):
        assert current(k * T_SEASON + 1.0) == name


def test_year_is_continuous_across_the_loop():
    before, after = Year.at(LOOP - 1e-4), Year.at(LOOP + 1e-4)
    assert before.snow == pytest.approx(after.snow, abs=1e-3)
    assert before.leafage == pytest.approx(after.leafage, abs=1e-3)


def test_leaves_in_summer_snow_in_winter():
    summer, winter = Year.at(T_SEASON * 1.5), Year.at(T_SEASON * 3.5)
    assert summer.leafage > 0.95 and summer.snow == 0.0
    assert winter.leafage == 0.0 and winter.snow > 0.95
