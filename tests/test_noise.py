import numpy as np

from dotscape.noise import fbm, hash2, lattice, ridge1, value2


def test_hash_is_deterministic_and_in_unit_range():
    a = hash2(np.arange(1000), np.arange(1000) * 3, seed=5)
    b = hash2(np.arange(1000), np.arange(1000) * 3, seed=5)
    assert np.array_equal(a, b)
    assert a.min() >= 0.0 and a.max() < 1.0


def test_different_seeds_give_different_noise():
    x = np.linspace(0, 20, 200)
    assert not np.allclose(value2(x, x, seed=1), value2(x, x, seed=2))


def test_value_noise_matches_lattice_at_integer_points():
    ix, iy = np.array([3, 10, 250]), np.array([4, 7, 1])
    assert np.allclose(value2(ix, iy, seed=9), lattice(ix, iy, seed=9))


def test_lattice_handles_negative_coordinates():
    assert np.allclose(
        lattice(np.array([-1]), np.array([-1]), 0), lattice(np.array([255]), np.array([255]), 0)
    )


def test_value_noise_is_continuous():
    x = np.linspace(0, 10, 10001)
    v = value2(x, np.full_like(x, 2.5), seed=3)
    assert np.abs(np.diff(v)).max() < 0.01


def test_fbm_and_ridge_stay_in_unit_range():
    yy, xx = np.mgrid[0:50, 0:50] * 0.13
    f = fbm(xx, yy, seed=4, octaves=5)
    r = ridge1(np.linspace(0, 30, 300), seed=4)
    for arr in (f, r):
        assert arr.min() >= 0.0 and arr.max() < 1.0
