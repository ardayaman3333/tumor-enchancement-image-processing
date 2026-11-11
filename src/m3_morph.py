"""Module 3: morphological enhancement, thresholding and mask clean-up (SPEC section 6).

enhance(img, method, **params) -> img, with methods
    'tophat'             se_radius           img + white_tophat - black_tophat, clipped to [0, 1]
    'multiscale_tophat'  radii (list)        img + mean_r(white_tophat_r) - mean_r(black_tophat_r)
    'gradient'           se_radius, alpha    img + alpha * (dilation - erosion)
segment(img, method='otsu', **params) -> bool mask   ('otsu', 'adaptive': block_size, offset)
clean_mask(mask, open_radius=2, close_radius=3, min_area=50) -> bool mask

Structuring elements are disks. Inputs and outputs of enhance are float32 images in [0, 1].
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import threshold_local, threshold_otsu

METHODS = ("tophat", "multiscale_tophat", "gradient")
SEGMENT_METHODS = ("otsu", "adaptive")

PARAM_GRIDS = {
    "tophat": {"se_radius": [3, 5, 9, 15, 20, 25]},
    "multiscale_tophat": {"radii": [[3, 5, 7], [3, 7, 11], [5, 10, 15], [5, 15, 25], [3, 9, 15, 21]]},
    "gradient": {"se_radius": [1, 2, 3, 5], "alpha": [0.2, 0.4, 0.6, 0.8, 1.0]},
    "adaptive": {"block_size": [31, 51, 71, 101], "offset": [-0.05, -0.02, 0.0, 0.02]},
}

DEFAULTS = {
    "tophat": {"se_radius": 9},
    "multiscale_tophat": {"radii": [3, 7, 11]},
    "gradient": {"se_radius": 2, "alpha": 0.4},
}


def _disk(radius: int) -> np.ndarray:
    r = int(radius)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def white_tophat(img, se_radius):
    """img - opening(img): bright details smaller than the structuring element."""
    return cv2.morphologyEx(img, cv2.MORPH_TOPHAT, _disk(se_radius))


def black_tophat(img, se_radius):
    """closing(img) - img: dark details smaller than the structuring element."""
    return cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, _disk(se_radius))


def tophat(img, se_radius=9):
    return img + white_tophat(img, se_radius) - black_tophat(img, se_radius)


def multiscale_tophat(img, radii=(3, 7, 11)):
    """Top-hat enhancement averaged over several scales.

    img + mean_r(white_tophat_r) - mean_r(black_tophat_r). A structure that is smaller than
    every structuring element is enhanced fully, larger structures in proportion to the number
    of scales that still contain them. (Taking the maximum over the scales instead would give
    the same image as the largest radius alone, because the top-hat response does not decrease
    when a disk grows.)
    """
    radii = list(radii)
    wth = np.mean([white_tophat(img, r) for r in radii], axis=0)
    bth = np.mean([black_tophat(img, r) for r in radii], axis=0)
    return img + wth - bth


def gradient(img, se_radius=2, alpha=0.4):
    """Add the morphological gradient (dilation - erosion) to the image with weight alpha."""
    grad = cv2.morphologyEx(img, cv2.MORPH_GRADIENT, _disk(se_radius))
    return img + float(alpha) * grad


_DISPATCH = {"tophat": tophat, "multiscale_tophat": multiscale_tophat, "gradient": gradient}


def enhance(img: np.ndarray, method: str, **params) -> np.ndarray:
    """Morphological enhancement of a float32 [0, 1] grayscale image. Returns float32 in [0, 1]."""
    if method not in _DISPATCH:
        raise ValueError(f"unknown morphology method {method!r}; choose from {METHODS}")
    img = np.ascontiguousarray(img, dtype=np.float32)
    kwargs = {**DEFAULTS[method], **params}
    out = _DISPATCH[method](img, **kwargs)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def segment(img: np.ndarray, method: str = "otsu", **params) -> np.ndarray:
    """Threshold the image; bright pixels are foreground.

    'otsu'      global threshold that maximizes the between-class variance.
    'adaptive'  local Gaussian-weighted mean threshold (block_size odd, offset subtracted
                from the local mean; negative offset = stricter).
    """
    img = np.asarray(img, dtype=np.float32)
    if img.size == 0 or float(img.max()) <= float(img.min()):
        return np.zeros(img.shape, dtype=bool)
    if method == "otsu":
        return img > threshold_otsu(img)
    if method == "adaptive":
        block_size = int(params.get("block_size", 51))
        if block_size % 2 == 0:
            block_size += 1
        offset = float(params.get("offset", 0.0))
        return img > threshold_local(img, block_size, method="gaussian", offset=offset)
    raise ValueError(f"unknown segmentation method {method!r}; choose from {SEGMENT_METHODS}")


def clean_mask(mask: np.ndarray, open_radius: int = 2, close_radius: int = 3, min_area: int = 50) -> np.ndarray:
    """Opening (remove specks), closing (fill gaps), then drop components smaller than min_area."""
    m = np.asarray(mask, dtype=bool).astype(np.uint8)
    if open_radius and open_radius > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _disk(open_radius))
    if close_radius and close_radius > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _disk(close_radius))
    if min_area and min_area > 0:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        keep = np.zeros(n, dtype=bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
        m = keep[labels].astype(np.uint8)
    return m.astype(bool)
