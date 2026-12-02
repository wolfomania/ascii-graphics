import numpy as np

from dotscape.draw import box_blur


def test_box_blur_preserves_mean_of_constant_and_spreads_spike():
    flat = np.full((8, 8), 0.3, np.float32)
    assert np.allclose(box_blur(flat, 2), 0.3)
    spike = np.zeros((9, 9), np.float32)
    spike[4, 4] = 9.0
    assert np.isclose(box_blur(spike, 1)[3:6, 3:6], 1.0).all()
