import numpy as np

from dotscape.draw import blend, blob_field, box_blur, mix, put, segment_mask, smooth, stamp


def test_smooth_clamps_and_eases():
    assert smooth(-1.0) == 0.0 and smooth(2.0) == 1.0
    assert smooth(0.5) == 0.5


def test_mix_and_blend_with_mask():
    a = np.zeros((2, 2, 3), np.float32)
    out = blend(a, np.array([1, 1, 1], np.float32), np.array([[0, 1], [0.5, 0]], np.float32))
    assert out[0, 1, 0] == 1.0 and out[1, 0, 0] == 0.5 and out[0, 0, 0] == 0.0
    assert np.allclose(mix(a, a + 2, 0.25), 0.5)


def test_segment_mask_covers_line_and_respects_out():
    m = segment_mask((20, 20), (2, 10), (17, 10), 1.0)
    assert m[10, 2:18].all() and not m[5].any()
    out = np.zeros((20, 20), bool)
    segment_mask((20, 20), (10, 2), (10, 17), 1.0, out=out)
    segment_mask((20, 20), (2, 10), (17, 10), 1.0, out=out)
    assert out[10, 3] and out[3, 10]


def test_stamp_draws_discs_and_ignores_offscreen_points():
    m = stamp(
        np.zeros((10, 10), bool), np.array([5.0, -50.0]), np.array([5.0, 3.0]), np.array([1.0, 2.0])
    )
    assert m.sum() == 5  # a radius-1 disc is a plus sign


def test_blob_field_peaks_at_centres():
    f = blob_field((30, 30), np.array([10.0]), np.array([12.0]), radius=5.0)
    assert f[12, 10] == f.max() and f[0, 0] == 0.0


def test_box_blur_preserves_mean_of_constant_and_spreads_spike():
    flat = np.full((8, 8), 0.3, np.float32)
    assert np.allclose(box_blur(flat, 2), 0.3)
    spike = np.zeros((9, 9), np.float32)
    spike[4, 4] = 9.0
    assert np.isclose(box_blur(spike, 1)[3:6, 3:6], 1.0).all()


def test_put_only_draws_inside_canvas():
    img = np.zeros((4, 4, 3), np.float32)
    assert put(img, 1, 2, (1, 0, 0))
    assert not put(img, 9, 9, (1, 0, 0))
    assert img[2, 1, 0] == 1.0
