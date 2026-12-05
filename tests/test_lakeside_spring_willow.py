"""The willow's spring flush: pale yellow-green and cream catkins, never autumn's gold."""

import colorsys

import numpy as np
import pytest

from dotscape.scenes import lakeside_spring_sap as sap

F32 = np.float32


def hue(colour) -> float:
    """Hue of an RGB colour in degrees."""
    return colorsys.rgb_to_hsv(*map(float, colour))[0] * 360


@pytest.fixture(scope="module")
def dots():
    rng = np.random.default_rng(3)
    n = 6000
    return rng.uniform(0, 135, n).astype(F32), rng.uniform(40, 100, n).astype(F32), rng.random(n)


def test_a_bare_strand_in_the_sap_takes_a_float32_colour_for_each_dot(dots):
    x, y, tone = dots
    colour = sap.frond_sap(tone, x, y, 7)
    assert colour.shape == (len(x), 3) and colour.dtype == F32
    assert 0.0 <= colour.min() and colour.max() <= 1.0


def test_about_a_tenth_of_the_dots_are_cream_catkins_and_the_rest_are_yellow_green(dots):
    x, y, tone = dots
    colour = sap.frond_sap(tone, x, y, 7)
    catkin = colour[:, 2] > 0.5  # a catkin is pale: much more blue in it than in a leaf
    assert catkin.mean() == pytest.approx(sap.CATKINS, abs=0.02)
    leafy = colour[~catkin]
    assert (leafy[:, 1] > leafy[:, 0]).all()  # greener than red: never gold
    hues = np.array([hue(c) for c in leafy[::40]])
    assert 65 <= hues.min() and hues.max() <= 100
    pale = colour[catkin][0]
    assert 55 <= hue(pale) <= 75 and pale.min() > 0.5


def test_the_catkins_are_the_same_dots_every_time_and_move_with_the_seed(dots):
    x, y, tone = dots
    assert np.array_equal(sap.frond_sap(tone, x, y, 7), sap.frond_sap(tone, x, y, 7))
    assert not np.array_equal(sap.frond_sap(tone, x, y, 7), sap.frond_sap(tone, x, y, 8))


def test_a_strand_keeps_its_winter_colour_until_the_sap_is_near_and_is_hidden_by_its_leaves():
    plain = np.tile(np.array([[0.3, 0.3, 0.3]], F32), (3, 1))
    flush = np.tile(np.array([[0.7, 0.8, 0.3]], F32), (3, 1))
    when = np.array([24.0, 25.0, 26.0], F32)

    early, shown = sap.frond_colour(plain, flush, when, 22.0)
    assert np.allclose(early, plain) and shown == pytest.approx(0.92)

    flushed, _ = sap.frond_colour(plain, flush, when, 23.9)
    assert np.allclose(flushed[0], flush[0], atol=0.05)  # about to leaf: all flush
    assert np.allclose(flushed[2], plain[2])  # the leaves are still far off

    _, hidden = sap.frond_colour(plain, flush, when, 24.9)
    assert hidden[0] == 0.0 and hidden[1] > 0.0


def test_a_newborn_leaf_is_fresh_green_not_gold_and_ripens_into_its_own_colour():
    base = np.array([[0.62, 0.74, 0.30], [0.16, 0.27, 0.08], [0.40, 0.55, 0.20]], F32)
    bud = np.array([0.19, 0.24, 0.25], F32)
    age = np.zeros(3, F32)

    born, cover = sap.ripen(base, bud, age, 24.5)
    assert (born[:, 1] > born[:, 0]).all()  # greener than red, so never mustard
    assert (born[:, 1] - born[:, 0] >= base[:, 1] - base[:, 0] - 0.02).all()
    assert cover.max() < 0.1  # born as good as clear: it fades in

    ripe, whole = sap.ripen(base, bud, np.full(3, 9.0, F32), 27.95)
    assert np.allclose(ripe, base, atol=1e-6)
    assert np.allclose(whole, 1.0)


def test_the_new_leaves_never_add_more_red_than_green():
    assert sap.LIME[1] > 2 * sap.LIME[0] > 0  # the old tint added 0.20 red to 0.15 green: gold
