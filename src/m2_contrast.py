"""Module 2: contrast and histogram methods (SPEC section 6).

enhance(img, method, **params) -> img, with methods
    'stretch'   p_low, p_high        percentile-based linear stretching
    'gamma'     gamma                power-law transform
    'he'                             global histogram equalization
    'clahe'     clip_limit, tile_grid  contrast-limited adaptive HE (OpenCV, 8-bit)
    'clahe_he'  clip_limit, tile_grid  CLAHE then HE
    'he_clahe'  clip_limit, tile_grid  HE then CLAHE

Inputs and outputs are float32 grayscale images in [0, 1]. HE and CLAHE work on an
8-bit quantization of the image (256 bins), as in the standard definitions.
"""
from __future__ import annotations

import cv2
import numpy as np

METHODS = ("stretch", "gamma", "he", "clahe", "clahe_he", "he_clahe")

PARAM_GRIDS = {
    "stretch": {"p_low": [0.5, 1, 2, 5], "p_high": [95, 98, 99, 99.5]},
    "gamma": {"gamma": [0.5, 0.6, 0.75, 0.9, 1.1, 1.25, 1.5]},
    "he": {},
    "clahe": {"clip_limit": [1, 2, 3, 4, 6], "tile_grid": [4, 8, 16]},
    "clahe_he": {"clip_limit": [1, 2, 3, 4, 6], "tile_grid": [4, 8, 16]},
    "he_clahe": {"clip_limit": [1, 2, 3, 4, 6], "tile_grid": [4, 8, 16]},
}

DEFAULTS = {
    "stretch": {"p_low": 1, "p_high": 99},
    "gamma": {"gamma": 0.75},
    "he": {},
    "clahe": {"clip_limit": 2, "tile_grid": 8},
    "clahe_he": {"clip_limit": 2, "tile_grid": 8},
    "he_clahe": {"clip_limit": 2, "tile_grid": 8},
}


def _to_u8(img):
    return np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)


def _from_u8(u8):
    return u8.astype(np.float32) / 255.0


def stretch(img, p_low=1, p_high=99):
    """Linear stretch: the p_low percentile maps to 0 and the p_high percentile to 1 (clipped)."""
    lo, hi = np.percentile(img, [p_low, p_high])
    if hi <= lo:
        return img.copy()
    return (img - lo) / (hi - lo)


def gamma_correct(img, gamma=0.75):
    """Power-law transform out = in ** gamma (gamma < 1 brightens, gamma > 1 darkens)."""
    return np.power(np.clip(img, 0.0, 1.0), float(gamma))


def he(img):
    """Global histogram equalization: map each gray level through the normalized CDF."""
    return _from_u8(cv2.equalizeHist(_to_u8(img)))


def clahe(img, clip_limit=2, tile_grid=8):
    """CLAHE: per-tile equalization with a clipped histogram, bilinear blending between tiles."""
    op = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid)))
    return _from_u8(op.apply(_to_u8(img)))


def clahe_he(img, clip_limit=2, tile_grid=8):
    return he(clahe(img, clip_limit, tile_grid))


def he_clahe(img, clip_limit=2, tile_grid=8):
    return clahe(he(img), clip_limit, tile_grid)


_DISPATCH = {
    "stretch": stretch,
    "gamma": gamma_correct,
    "he": he,
    "clahe": clahe,
    "clahe_he": clahe_he,
    "he_clahe": he_clahe,
}


def enhance(img: np.ndarray, method: str, **params) -> np.ndarray:
    """Enhance contrast of a float32 [0, 1] grayscale image. Returns float32 in [0, 1]."""
    if method not in _DISPATCH:
        raise ValueError(f"unknown contrast method {method!r}; choose from {METHODS}")
    img = np.ascontiguousarray(img, dtype=np.float32)
    kwargs = {**DEFAULTS[method], **params}
    out = _DISPATCH[method](img, **kwargs)
    return np.clip(out, 0.0, 1.0).astype(np.float32)
