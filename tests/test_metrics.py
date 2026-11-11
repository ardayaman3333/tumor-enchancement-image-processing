import cv2
import numpy as np
import pytest

from src import metrics as M


def _disk_mask(shape=(128, 128), center=(64, 64), radius=15):
    y, x = np.ogrid[:shape[0], :shape[1]]
    return (y - center[0]) ** 2 + (x - center[1]) ** 2 <= radius ** 2


def test_dice_and_iou_perfect_and_disjoint():
    a = _disk_mask()
    b = _disk_mask(center=(20, 20), radius=5)
    assert M.dice(a, a) == 1.0 and M.iou(a, a) == 1.0
    assert M.dice(a, b) == 0.0 and M.iou(a, b) == 0.0
    assert M.dice(np.zeros_like(a), a) == 0.0


def test_dice_half_overlap():
    a = np.zeros((10, 10), bool)
    a[:, :4] = True
    b = np.zeros((10, 10), bool)
    b[:, 2:6] = True
    assert M.dice(a, b) == pytest.approx(0.5)
    assert M.iou(a, b) == pytest.approx(20 / 60)


def test_ring_excludes_tumor_and_outside_head():
    mask = _disk_mask()
    ring = M.ring_mask(mask)
    assert ring.any() and not (ring & mask).any()
    # the ring lies within 10 px of the tumor
    assert not (ring & ~_disk_mask(radius=26)).any()
    original = np.ones(mask.shape, np.float32)
    original[:, :60] = 0.0  # left part is outside the head
    ring2 = M.ring_mask(mask, original)
    assert not ring2[:, :60].any() and 0 < ring2.sum() < ring.sum()


def test_psnr_and_ssim():
    rng = np.random.default_rng(0)
    ref = rng.random((64, 64)).astype(np.float32)
    assert M.psnr(ref, ref) == float("inf")
    assert M.ssim(ref, ref) == pytest.approx(1.0)
    assert M.psnr(ref, ref + 0.1) == pytest.approx(20.0, abs=1e-3)  # mse = 0.01
    assert M.ssim(ref, rng.random((64, 64)).astype(np.float32)) < 0.2


def test_contrast_and_cnr_increase_with_tumor_brightness():
    rng = np.random.default_rng(0)
    mask = _disk_mask()
    base = (0.4 + 0.02 * rng.standard_normal(mask.shape)).astype(np.float32)
    weak, strong = base.copy(), base.copy()
    weak[mask] += 0.05
    strong[mask] += 0.3
    assert M.tumor_contrast(strong, mask) > M.tumor_contrast(weak, mask) > 0
    assert M.cnr(strong, mask) > M.cnr(weak, mask) > 0


def test_contrast_metrics_are_invariant_to_linear_range_changes():
    rng = np.random.default_rng(1)
    mask = _disk_mask()
    img = (0.3 + 0.05 * rng.standard_normal(mask.shape)).astype(np.float32)
    img[mask] += 0.2
    half = 0.5 * img + 0.1
    assert M.cnr(img, mask) == pytest.approx(M.cnr(half, mask), rel=1e-3)
    assert M.tumor_contrast(img, mask) == pytest.approx(M.tumor_contrast(half, mask), rel=1e-3)
    assert M.boundary_sharpness(img, mask) == pytest.approx(M.boundary_sharpness(half, mask), rel=1e-3)


def test_boundary_sharpness_drops_after_blur():
    mask = _disk_mask()
    img = np.full(mask.shape, 0.2, np.float32)
    img[mask] = 0.8
    img[0, 0], img[0, 1] = 0.0, 1.0  # pin the percentile range
    blurred = cv2.GaussianBlur(img, (0, 0), 3)
    assert M.boundary_sharpness(img, mask) > 2 * M.boundary_sharpness(blurred, mask)


def test_roi_box_margin_and_clipping():
    mask = np.zeros((100, 100), bool)
    mask[30:40, 50:70] = True
    assert M.roi_box(mask, margin=20) == (10, 60, 30, 90)
    mask2 = np.zeros((100, 100), bool)
    mask2[0:5, 95:100] = True
    assert M.roi_box(mask2, margin=20) == (0, 25, 75, 100)


def test_roi_dice_uses_only_the_box_and_largest_component():
    mask = _disk_mask(shape=(200, 200), center=(100, 100), radius=20)
    img = np.full(mask.shape, 0.2, np.float32)
    img[mask] = 0.9
    img[5:60, 5:60] = 1.0       # bright distractor, larger than the tumor, far from it
    img[72:74, 72:74] = 1.0     # small speck inside the ROI box

    def seg(x):
        return x > 0.5

    assert M.roi_dice(img, mask, seg) == pytest.approx(1.0)
    assert M.whole_slice_dice(img, mask, seg) < 1.0
    pred = M.roi_segment(img, mask, seg)
    assert pred.shape == mask.shape and not pred[5:60, 5:60].any()


def test_largest_component_of_empty_mask_is_empty():
    assert not M.largest_component(np.zeros((8, 8), bool)).any()


def test_timed_returns_result_and_seconds():
    out, seconds = M.timed(lambda a, b: a + b, 2, 3)
    assert out == 5 and seconds >= 0.0
    assert M.mean_runtime(lambda x: x * 2, [np.zeros(4), np.zeros(4)]) >= 0.0
