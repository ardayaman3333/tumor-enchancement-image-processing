import numpy as np
import pytest

from src import m1_denoise as m1
from src.data import add_noise

PARAMS = {
    "gaussian": {"sigma": 1.5},
    "median": {"ksize": 5},
    "bilateral": {"sigma_color": 0.15, "sigma_space": 3.0},
    "anisotropic": {"n_iter": 20, "kappa": 0.12, "gamma": 0.25},
    "nlm": {"h": 0.06, "patch_size": 5, "patch_distance": 5},
}


def _step_image(n=96):
    img = np.full((n, n), 0.2, np.float32)
    img[:, n // 2:] = 0.8
    return img


@pytest.mark.parametrize("method", m1.METHODS)
def test_output_shape_dtype_range(method):
    rng = np.random.default_rng(0)
    img = rng.random((64, 64)).astype(np.float32)
    out = m1.denoise(img, method, **PARAMS[method])
    assert out.shape == img.shape and out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0


@pytest.mark.parametrize("method", m1.METHODS)
def test_constant_image_stays_constant(method):
    img = np.full((48, 48), 0.37, np.float32)
    out = m1.denoise(img, method, **PARAMS[method])
    assert np.allclose(out, 0.37, atol=1e-4)


@pytest.mark.parametrize("method", m1.METHODS)
def test_noise_std_is_reduced(method):
    clean = np.full((96, 96), 0.5, np.float32)
    noisy = add_noise(clean, 10, "gaussian", rng=np.random.default_rng(1))
    out = m1.denoise(noisy, method, **PARAMS[method])
    assert (out - clean).std() < 0.8 * (noisy - clean).std()


@pytest.mark.parametrize("method", ["bilateral", "anisotropic"])
def test_edge_is_preserved_better_than_by_gaussian(method):
    clean = _step_image()
    noisy = add_noise(clean, 10, "gaussian", rng=np.random.default_rng(2))
    cols = slice(clean.shape[1] // 2 - 3, clean.shape[1] // 2 + 3)  # band around the edge
    err_gauss = np.abs(m1.denoise(noisy, "gaussian", sigma=2.0) - clean)[:, cols].mean()
    err_edge = np.abs(m1.denoise(noisy, method, **PARAMS[method]) - clean)[:, cols].mean()
    assert err_edge < err_gauss


def test_every_method_has_a_param_grid_with_valid_names():
    assert set(m1.PARAM_GRIDS) == set(m1.METHODS)
    img = np.random.default_rng(0).random((32, 32)).astype(np.float32)
    for method, grid in m1.PARAM_GRIDS.items():
        first = {k: v[0] for k, v in grid.items()}
        assert m1.denoise(img, method, **first).shape == img.shape


def test_perona_malik_rejects_unstable_step():
    with pytest.raises(ValueError):
        m1.perona_malik(np.zeros((8, 8), np.float32), gamma=0.3)


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        m1.denoise(np.zeros((8, 8), np.float32), "wavelet")
