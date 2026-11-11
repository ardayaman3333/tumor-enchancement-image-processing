import numpy as np
import pytest

from src import m3_morph as m3


def _blob_image(n=128, radius=4, bg=0.4, fg=0.6):
    y, x = np.ogrid[:n, :n]
    blob = (y - n // 2) ** 2 + (x - n // 2) ** 2 <= radius ** 2
    img = np.full((n, n), bg, np.float32)
    img[blob] = fg
    return img, blob


def test_tophat_of_a_flat_image_is_zero():
    flat = np.full((64, 64), 0.5, np.float32)
    assert np.allclose(m3.white_tophat(flat, 5), 0.0)
    assert np.allclose(m3.black_tophat(flat, 5), 0.0)
    for method in m3.METHODS:
        assert np.allclose(m3.enhance(flat, method), flat)


def test_small_bright_blob_is_brightened_by_tophat():
    img, blob = _blob_image(radius=4)
    out = m3.enhance(img, "tophat", se_radius=9)
    assert out[blob].mean() > img[blob].mean() + 0.1
    far = np.zeros_like(blob)
    far[:20, :20] = True
    assert np.allclose(out[far], img[far])  # flat background is untouched


def test_blob_larger_than_the_structuring_element_is_not_enhanced():
    img, blob = _blob_image(radius=20)
    out = m3.enhance(img, "tophat", se_radius=5)
    inner = np.zeros_like(blob)
    inner[60:68, 60:68] = True
    assert np.allclose(out[inner], img[inner])


def test_multiscale_tophat_is_at_least_as_strong_as_single_scale():
    img, blob = _blob_image(radius=6)
    single = m3.enhance(img, "tophat", se_radius=3)
    multi = m3.enhance(img, "multiscale_tophat", radii=[3, 9, 15])
    assert multi[blob].mean() >= single[blob].mean()


def test_gradient_brightens_edges_only():
    img, blob = _blob_image(radius=20)
    out = m3.enhance(img, "gradient", se_radius=2, alpha=1.0)
    assert out.max() > img.max()
    assert out[64, 64] == pytest.approx(img[64, 64])
    assert np.allclose(m3.enhance(img, "gradient", se_radius=2, alpha=0.0), img)


def test_otsu_separates_a_bimodal_image_perfectly():
    rng = np.random.default_rng(0)
    img, blob = _blob_image(radius=25, bg=0.2, fg=0.8)
    img = np.clip(img + 0.01 * rng.standard_normal(img.shape), 0, 1).astype(np.float32)
    assert np.array_equal(m3.segment(img, "otsu"), blob)


def test_adaptive_threshold_finds_a_blob_on_a_gradient_background():
    n = 128
    ramp = np.tile(np.linspace(0.1, 0.7, n, dtype=np.float32), (n, 1))
    y, x = np.ogrid[:n, :n]
    blob = (y - 64) ** 2 + (x - 30) ** 2 <= 8 ** 2
    img = ramp.copy()
    img[blob] += 0.15
    pred = m3.segment(img, "adaptive", block_size=51, offset=-0.05)
    assert pred[blob].mean() > 0.9
    assert pred[~blob].mean() < 0.1


def test_segment_constant_image_is_empty():
    assert not m3.segment(np.full((16, 16), 0.5, np.float32), "otsu").any()


def test_clean_mask_removes_small_specks_and_fills_gaps():
    mask = np.zeros((100, 100), bool)
    mask[30:70, 30:70] = True
    mask[50, 50] = False          # one-pixel hole
    mask[5, 5] = True             # one-pixel speck
    mask[10:14, 80:84] = True     # 16 px component, survives opening but is below min_area
    out = m3.clean_mask(mask, open_radius=1, close_radius=2, min_area=50)
    assert not out[5, 5] and not out[10:14, 80:84].any()
    assert out[50, 50] and out[35:65, 35:65].all()


def test_output_dtype_and_range():
    rng = np.random.default_rng(0)
    img = rng.random((64, 64)).astype(np.float32)
    for method, grid in m3.PARAM_GRIDS.items():
        if method == "adaptive":
            continue
        first = {k: v[0] for k, v in grid.items()}
        out = m3.enhance(img, method, **first)
        assert out.dtype == np.float32 and out.shape == img.shape
        assert out.min() >= 0.0 and out.max() <= 1.0


def test_unknown_methods_raise():
    with pytest.raises(ValueError):
        m3.enhance(np.zeros((8, 8), np.float32), "watershed")
    img = np.random.default_rng(0).random((8, 8)).astype(np.float32)
    with pytest.raises(ValueError):
        m3.segment(img, "kmeans")
