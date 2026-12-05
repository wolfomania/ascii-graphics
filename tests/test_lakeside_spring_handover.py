"""The thaw's wave crosses the far side and the lake, then the season tracks take them back."""

import numpy as np
import pytest

from dotscape.scenes import lakeside_light as light
from dotscape.scenes import lakeside_sky as sky
from dotscape.scenes import lakeside_spring_horizon as horizon
from dotscape.scenes.lakeside import LAKE_END, LOOP, WATER

F32 = np.float32
HANDOVER = 27.0  # the second at which the wave stops being used, on the far side and the lake


def test_the_lake_turns_from_winter_to_summer_as_the_wave_reaches_each_dot():
    rows, width = 36, 135
    summer, autumn, winter = (np.full((rows, 3), c, F32) for c in (0.8, 0.5, 0.2))
    tones = np.stack([summer, autumn, winter])
    when = horizon.lake_when(rows, width, 7)

    before = horizon.thawed_water(tones, when, when.min() - 5.0)
    after = horizon.thawed_water(tones, when, when.max() + 5.0)

    assert before.shape == after.shape == (rows, width, 3)
    assert np.allclose(before, 0.2) and np.allclose(after, 0.8)
    middle = horizon.thawed_water(tones, when, float(np.median(when)))
    assert 0.2 < middle.mean() < 0.8


def test_the_wave_has_crossed_every_dot_before_the_tracks_take_over(lakeside):
    assert lakeside.lake_when.max() + horizon.LAKE_WIDTH < HANDOVER
    assert lakeside.far.when.max() + horizon.WIDTH < HANDOVER


@pytest.mark.parametrize("t", [HANDOVER, 27.5, LOOP - 1 / 30, 0.0, 0.2, 0.39])
def test_no_winter_is_left_in_the_water_track_once_the_wave_has_gone_by(t):
    assert light.season_mix(t, light.WATER_TURN, light.WATER_COLD)[2] == pytest.approx(0.0)


@pytest.mark.parametrize("t", [HANDOVER, 27.5, LOOP - 1 / 30, 0.0, 0.3])
def test_no_winter_is_left_in_the_far_side_once_the_wave_has_gone_by(t):
    assert sky.season_mix(t)[sky.WINTER] == pytest.approx(0.0)


def steps(lakeside, rows: slice, mask=None):
    """How far the dots of ``rows`` move between frames just before, at and just after the
    handover, as the mean (or, with a mask, the median) of what each dot's colour changes by."""
    frame = 1 / 30

    def step(t: float) -> float:
        moved = np.abs(lakeside.draw(t) - lakeside.draw(t + frame)).max(-1)[rows]
        return float(np.mean(moved) if mask is None else np.median(moved[mask[rows]]))

    return step(HANDOVER - 0.1), step(HANDOVER - frame), step(HANDOVER)


def test_the_far_side_does_not_step_in_colour_when_the_wave_hands_it_back(lakeside):
    before, at, after = steps(lakeside, slice(0, WATER))
    assert at < max(before, after) + 0.001


def test_the_lake_does_not_step_in_colour_when_the_wave_hands_it_back(lakeside):
    # the median ignores the sparkles, which are dealt anew every tenth of a second
    before, at, after = steps(lakeside, slice(WATER, LAKE_END), lakeside.water)
    assert at < max(before, after) + 0.002
