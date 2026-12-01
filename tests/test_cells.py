"""Direct tests for the cell-canvas geometry helpers in dotscape.cells."""

import numpy as np
import pytest

from dotscape.cells import along, blobs, capsules, catmull, line, lookup, polygon, rank, splat

H, W = 12, 16
Y, X = np.mgrid[0:H, 0:W].astype(np.float32)


def test_along_interpolates_a_profile_given_in_any_order():
    out = along([(10, 4.0), (0, 0.0)], np.array([0.0, 5.0, 10.0, 20.0]))
    assert out.dtype == np.float32
    assert out.tolist() == [0.0, 2.0, 4.0, 4.0]


def test_rank_spreads_masked_values_evenly_and_leaves_the_rest_at_zero():
    values = np.array([[5.0, 1.0, 3.0, 9.0]])
    mask = np.array([[True, True, True, False]])
    assert rank(values, mask).tolist() == [[1.0, 0.0, 0.5, 0.0]]


def test_blobs_peak_at_each_spot_centre_with_its_weight():
    field = blobs(X, Y, [(4, 6, 2, 2, 0.5)])
    assert field[6, 4] == pytest.approx(0.5)
    assert field[6, 12] < 1e-6


def test_polygon_covers_the_cells_whose_centres_lie_inside():
    inside = polygon(X, Y, [(2, 2), (6, 2), (6, 5), (2, 5)])
    assert inside.sum() == 4 * 3
    assert inside[2:5, 2:6].all()


def test_line_covers_the_cells_on_it_and_fades_away_from_it():
    cover = line(X, Y, (2, 5), (12, 5))
    assert cover.dtype == np.float32
    assert cover[5, 2:13].min() == pytest.approx(1.0)
    assert cover[8, 7] == 0.0


def test_line_with_coincident_endpoints_draws_a_dot_instead_of_nan():
    with np.errstate(all="raise"):
        cover = line(X, Y, (5, 5), (5, 5))
    assert np.isfinite(cover).all()
    assert cover[5, 5] == pytest.approx(1.0)
    assert cover[0, 0] == 0.0


def test_capsules_ignore_a_repeated_vertex():
    pts = [(2, 5, 0.5), (8, 5, 0.5), (8, 5, 0.5), (8, 10, 0.5)]
    with np.errstate(all="raise"):
        cover = capsules(X, Y, pts)
    assert np.isfinite(cover).all()
    assert cover[5, 4] == pytest.approx(1.0)
    assert cover[9, 8] == pytest.approx(1.0)


def test_catmull_passes_through_its_keys_and_is_none_outside_them():
    keys = ((0.0, 0.0, 0.0), (1.0, 10.0, 5.0), (2.0, 20.0, 0.0))
    assert catmull(keys, 1.0) == pytest.approx((10.0, 5.0))
    assert catmull(keys, -0.1) is None
    assert catmull(keys, 2.1) is None


def test_splat_blends_by_alpha_and_skips_cells_off_the_canvas():
    img = np.zeros((H, W, 3), np.float32)
    splat(img, [3, -5, W], [4, 4, 4], (1.0, 1.0, 1.0), 0.25)
    assert img[4, 3].tolist() == [0.25, 0.25, 0.25]
    assert img.sum() == pytest.approx(0.75)


def test_splat_skips_positions_just_left_of_or_above_the_canvas():
    img = np.zeros((H, W, 3), np.float32)
    splat(img, [-0.5, 3.0], [3.0, -0.5], (1.0, 1.0, 1.0), 1.0)
    assert img.sum() == 0.0


def test_lookup_reads_the_table_at_its_points_and_blends_between_them():
    table = np.array([[0.0, 10.0], [20.0, 30.0]])
    out = lookup(table, np.array([0.0, 1.0, 0.5, 0.5]), np.array([0.0, 1.0, 0.0, 0.5]))
    assert out.dtype == np.float32
    assert out.tolist() == [0.0, 30.0, 5.0, 15.0]


def test_lookup_reads_edge_values_beyond_the_table():
    table = np.array([[0.0, 10.0], [20.0, 30.0]])
    assert lookup(table, np.array([-3.0, 5.0]), np.array([-1.0, 9.0])).tolist() == [0.0, 30.0]
