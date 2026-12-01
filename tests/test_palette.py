import numpy as np
import pytest

from dotscape.palette import BAYER4, palette_array, quantize


def test_bayer_matrix_has_16_distinct_thresholds():
    assert sorted(BAYER4.ravel().tolist()) == pytest.approx([(i + 0.5) / 16 for i in range(16)])


def test_quantize_only_outputs_palette_colours():
    rng = np.random.default_rng(0)
    img = rng.random((40, 30, 3)).astype(np.float32)
    out = quantize(img)
    pal = {tuple(c) for c in palette_array().tolist()}
    assert out.shape == img.shape
    assert {tuple(c) for c in out.reshape(-1, 3).tolist()} <= pal


def test_quantize_keeps_overall_brightness():
    img = np.full((32, 32, 3), 0.5, np.float32)
    assert abs(quantize(img).mean() - 0.5) < 0.12


def test_quantize_rejects_wrong_shape():
    with pytest.raises(ValueError, match="expected"):
        quantize(np.zeros((4, 4), np.float32))
