"""All evaluation metrics, the background ring and the ROI helpers (SPEC section 5).

Conventions
- Images are float32 in [0, 1]; masks are bool arrays of the same shape.
- T = ground-truth tumor mask. B = dilate(T, disk(10)) minus T, excluding pixels where the
  ORIGINAL image is 0 (outside the head). Pass ``original=`` when ``img`` is a processed image.
- Contrast-type metrics (tumor_contrast, cnr, boundary_sharpness) first rescale the image to
  [0, 1] with its 1st and 99th percentiles, so methods that change the dynamic range are
  compared fairly.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
from skimage.metrics import structural_similarity

RING_RADIUS = 10


# --------------------------------------------------------------------------- helpers
def disk(radius: int) -> np.ndarray:
    """Binary disk structuring element of the given radius (uint8)."""
    r = int(radius)
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= r * r).astype(np.uint8)


def rescale_percentile(img: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> np.ndarray:
    """Clip to the [p_low, p_high] percentiles and rescale to [0, 1]."""
    img = np.asarray(img, dtype=np.float32)
    lo, hi = np.percentile(img, [p_low, p_high])
    if hi <= lo:
        return np.zeros_like(img, dtype=np.float32)
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def ring_mask(mask: np.ndarray, original: np.ndarray | None = None, radius: int = RING_RADIUS) -> np.ndarray:
    """Background ring B around the tumor: dilate(T, disk(radius)) minus T, inside the head."""
    mask = np.asarray(mask, dtype=bool)
    dil = cv2.dilate(mask.astype(np.uint8), disk(radius)).astype(bool)
    ring = dil & ~mask
    if original is not None:
        ring &= np.asarray(original) > 0
    return ring


def contour_mask(mask: np.ndarray) -> np.ndarray:
    """Contour pixels of T: T minus its 3x3 erosion."""
    mask = np.asarray(mask, dtype=bool)
    er = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return mask & ~er


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest 8-connected component (empty mask stays empty)."""
    mask = np.asarray(mask, dtype=bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=bool)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == best


# --------------------------------------------------------------------------- fidelity
def psnr(ref: np.ndarray, img: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB with data_range = 1."""
    mse = float(np.mean((np.asarray(ref, np.float64) - np.asarray(img, np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10(1.0 / mse))


def ssim(ref: np.ndarray, img: np.ndarray) -> float:
    """Structural similarity (skimage) with data_range = 1."""
    return float(structural_similarity(np.asarray(ref, np.float32), np.asarray(img, np.float32), data_range=1.0))


# --------------------------------------------------------------------------- contrast-type
def _tumor_ring_stats(img, mask, original):
    mask = np.asarray(mask, dtype=bool)
    ring = ring_mask(mask, img if original is None else original)
    r = rescale_percentile(img)
    if not mask.any() or not ring.any():
        return float("nan"), float("nan"), float("nan")
    return float(r[mask].mean()), float(r[ring].mean()), float(r[ring].std())


def tumor_contrast(img: np.ndarray, mask: np.ndarray, original: np.ndarray | None = None) -> float:
    """|mean(img[T]) - mean(img[B])| on the percentile-rescaled image."""
    mt, mb, _ = _tumor_ring_stats(img, mask, original)
    return abs(mt - mb)


def cnr(img: np.ndarray, mask: np.ndarray, original: np.ndarray | None = None) -> float:
    """Contrast-to-noise ratio |mean(T) - mean(B)| / std(B) on the percentile-rescaled image."""
    mt, mb, sb = _tumor_ring_stats(img, mask, original)
    if not np.isfinite(sb) or sb < 1e-8:
        return float("nan")
    return abs(mt - mb) / sb


def ring_std(img: np.ndarray, mask: np.ndarray, original: np.ndarray | None = None) -> float:
    """std of the percentile-rescaled image inside the ring B (used as a noise-amplification measure)."""
    return _tumor_ring_stats(img, mask, original)[2]


def boundary_sharpness(img: np.ndarray, mask: np.ndarray) -> float:
    """Mean Sobel gradient magnitude over the contour pixels of T (percentile-rescaled image)."""
    contour = contour_mask(mask)
    if not contour.any():
        return float("nan")
    r = rescale_percentile(img)
    gx = cv2.Sobel(r, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(r, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.hypot(gx, gy)[contour].mean())


# --------------------------------------------------------------------------- overlap
def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice coefficient. Two empty masks give 1."""
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    denom = int(pred.sum()) + int(gt.sum())
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred, gt).sum() / denom)


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Intersection over union. Two empty masks give 1."""
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    union = int(np.logical_or(pred, gt).sum())
    if union == 0:
        return 1.0
    return float(np.logical_and(pred, gt).sum() / union)


# --------------------------------------------------------------------------- ROI evaluation
def roi_box(mask: np.ndarray, margin: int = 20) -> tuple[int, int, int, int]:
    """Bounding box (r0, r1, c0, c1) of the GT mask expanded by margin pixels, clipped to the image.

    r1 and c1 are exclusive. This is the Cheng-style augmented tumor region.
    """
    mask = np.asarray(mask, dtype=bool)
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        return 0, mask.shape[0], 0, mask.shape[1]
    r0 = max(int(rows[0]) - margin, 0)
    r1 = min(int(rows[-1]) + 1 + margin, mask.shape[0])
    c0 = max(int(cols[0]) - margin, 0)
    c1 = min(int(cols[-1]) + 1 + margin, mask.shape[1])
    return r0, r1, c0, c1


def roi_segment(img: np.ndarray, mask: np.ndarray, seg_fn, margin: int = 20) -> np.ndarray:
    """Run seg_fn only inside roi_box(mask), keep the largest component, return a full-size mask."""
    r0, r1, c0, c1 = roi_box(mask, margin)
    pred_roi = np.asarray(seg_fn(np.ascontiguousarray(img[r0:r1, c0:c1])), dtype=bool)
    out = np.zeros(np.asarray(mask).shape, dtype=bool)
    out[r0:r1, c0:c1] = largest_component(pred_roi)
    return out


def roi_dice(img: np.ndarray, mask: np.ndarray, seg_fn, margin: int = 20) -> float:
    """Dice of the ROI-restricted segmentation against the GT.

    The GT bounding box tells the method WHERE the tumor is, so this isolates the effect of the
    enhancement on separability. It is a semi-supervised evaluation, not a detection result.
    """
    return dice(roi_segment(img, mask, seg_fn, margin), mask)


def whole_slice_segment(img: np.ndarray, seg_fn) -> np.ndarray:
    """Run seg_fn on the full slice and keep the largest component (no GT information used)."""
    return largest_component(np.asarray(seg_fn(img), dtype=bool))


def whole_slice_dice(img: np.ndarray, mask: np.ndarray, seg_fn) -> float:
    """Dice of the full-slice segmentation (largest component) against the GT. Expectedly low."""
    return dice(whole_slice_segment(img, seg_fn), mask)


# --------------------------------------------------------------------------- runtime
def timed(fn, *args, **kwargs):
    """Call fn and return (result, seconds) measured with time.perf_counter."""
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0


def mean_runtime(fn, images, repeats: int = 1) -> float:
    """Mean seconds per image of fn(img) over the given images."""
    times = []
    for img in images:
        for _ in range(repeats):
            times.append(timed(fn, img)[1])
    return float(np.mean(times)) if times else float("nan")
