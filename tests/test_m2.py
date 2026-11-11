import numpy as np
import pytest

from src import m2_contrast as m2


def _skewed_image(n=128, seed=0):
    """Dark, low-contrast image: most pixels near 0.1-0.3."""
    rng = np.random.default_rng(seed)
    return np.clip(rng.beta(2, 8, (n, n)), 0, 1).astype(np.float32)


@pytest.mark.parametrize("method", m2.METHODS)
def test_output_shape_dtype_range(method):
    img = _skewed_image()
    out = m2.enhance(img, method)
    assert out.shape == img.shape and out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_gamma_one_is_identity():
    img = _skewed_image()
    assert np.allclose(m2.enhance(img, "gamma", gamma=1.0), img, atol=1e-6)


def test_gamma_below_one_brightens_and_above_one_darkens():
    img = _skewed_image()
    assert m2.enhance(img, "gamma", gamma=0.5).mean() > img.mean()
    assert m2.enhance(img, "gamma", gamma=1.5).mean() < img.mean()


def test_stretch_uses_the_full_range():
    img = 0.3 + 0.2 * _skewed_image()
    out = m2.enhance(img, "stretch", p_low=1, p_high=99)
    assert out.min() == 0.0 and out.max() == 1.0
    assert out.std() > img.std()


def test_he_flattens_a_skewed_histogram():
    img = _skewed_image()
    out = m2.enhance(img, "he")
    hist_in, _ = np.histogram(img, bins=10, range=(0, 1))
    hist_out, _ = np.histogram(out, bins=10, range=(0, 1))
    # a flat histogram has a much smaller spread between bins
    assert hist_out.std() < 0.3 * hist_in.std()
    assert abs(out.mean() - 0.5) < 0.05


def test_clahe_with_tiny_clip_limit_is_close_to_identity():
    # 512x512 as in the dataset: each 64x64 tile has many more pixels than gray levels, so a
    # fully clipped histogram is almost uniform and the mapping is almost linear.
    img = _skewed_image(512)
    out = m2.enhance(img, "clahe", clip_limit=0.01, tile_grid=8)
    assert np.abs(out - img).mean() < 0.02
    strong = m2.enhance(img, "clahe", clip_limit=6, tile_grid=8)
    assert np.abs(strong - img).mean() > np.abs(out - img).mean()


def test_hybrid_orders_differ():
    img = _skewed_image()
    a = m2.enhance(img, "clahe_he", clip_limit=3, tile_grid=8)
    b = m2.enhance(img, "he_clahe", clip_limit=3, tile_grid=8)
    assert not np.allclose(a, b)


def test_every_method_has_a_param_grid_with_valid_names():
    assert set(m2.PARAM_GRIDS) == set(m2.METHODS)
    img = _skewed_image(64)
    for method, grid in m2.PARAM_GRIDS.items():
        first = {k: v[0] for k, v in grid.items()}
        assert m2.enhance(img, method, **first).shape == img.shape


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        m2.enhance(np.zeros((8, 8), np.float32), "retinex")
