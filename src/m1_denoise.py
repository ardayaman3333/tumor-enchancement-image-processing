"""Module 1: noise reduction (SPEC section 6).

denoise(img, method, **params) -> img, with methods
    'gaussian'     sigma
    'median'       ksize
    'bilateral'    sigma_color, sigma_space
    'anisotropic'  n_iter, kappa, gamma   (Perona-Malik, implemented by us in numpy)
    'nlm'          h, patch_size, patch_distance   (skimage.restoration.denoise_nl_means)

Inputs and outputs are float32 grayscale images in [0, 1]. Intensity parameters
(sigma_color, kappa, h) are in [0, 1] units; spatial parameters are in pixels.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.restoration import denoise_nl_means

METHODS = ("gaussian", "median", "bilateral", "anisotropic", "nlm")

# Used for tuning on the val split (SPEC section 7). NLM is kept small because it is slow.
PARAM_GRIDS = {
    "gaussian": {"sigma": [0.5, 0.75, 1.0, 1.5, 2.0]},
    "median": {"ksize": [3, 5, 7]},
    "bilateral": {"sigma_color": [0.03, 0.05, 0.08, 0.12, 0.2], "sigma_space": [1.5, 2.0, 3.0, 5.0]},
    "anisotropic": {"n_iter": [5, 10, 20, 40], "kappa": [0.03, 0.05, 0.08, 0.12], "gamma": [0.15, 0.25]},
    "nlm": {"h": [0.02, 0.035, 0.05, 0.07], "patch_size": [5, 7], "patch_distance": [5]},
}

DEFAULTS = {
    "gaussian": {"sigma": 1.0},
    "median": {"ksize": 3},
    "bilateral": {"sigma_color": 0.08, "sigma_space": 2.0},
    "anisotropic": {"n_iter": 10, "kappa": 0.05, "gamma": 0.25},
    "nlm": {"h": 0.05, "patch_size": 5, "patch_distance": 5},
}


def _gaussian(img, sigma=1.0):
    return cv2.GaussianBlur(img, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma), borderType=cv2.BORDER_REFLECT)


def _median(img, ksize=3):
    ksize = int(ksize)
    if ksize <= 1:
        return img.copy()
    if ksize % 2 == 0:
        raise ValueError("median ksize must be odd")
    if ksize in (3, 5):  # OpenCV supports float32 only for these sizes
        return cv2.medianBlur(img, ksize)
    return ndi.median_filter(img, size=ksize, mode="reflect")


def _bilateral(img, sigma_color=0.08, sigma_space=2.0):
    # d <= 0 lets OpenCV derive the window from sigma_space
    return cv2.bilateralFilter(img, d=-1, sigmaColor=float(sigma_color), sigmaSpace=float(sigma_space),
                               borderType=cv2.BORDER_REFLECT)


def perona_malik(img, n_iter=10, kappa=0.05, gamma=0.25):
    """Perona-Malik anisotropic diffusion (4-neighbour, explicit scheme).

    I_{t+1} = I_t + gamma * sum_d g(|grad_d I|) * grad_d I,   g(x) = exp(-(x / kappa)^2)
    The exponential conduction function favours high-contrast edges over wide regions.
    gamma <= 0.25 keeps the explicit scheme stable. Borders use zero flux (Neumann).
    """
    if gamma > 0.25:
        raise ValueError("gamma must be <= 0.25 for a stable 4-neighbour scheme")
    u = np.asarray(img, dtype=np.float32).copy()
    k2 = np.float32(kappa) ** 2
    for _ in range(int(n_iter)):
        dn = np.zeros_like(u)
        ds = np.zeros_like(u)
        de = np.zeros_like(u)
        dw = np.zeros_like(u)
        dn[1:, :] = u[:-1, :] - u[1:, :]
        ds[:-1, :] = u[1:, :] - u[:-1, :]
        de[:, :-1] = u[:, 1:] - u[:, :-1]
        dw[:, 1:] = u[:, :-1] - u[:, 1:]
        u += np.float32(gamma) * (
            np.exp(-(dn * dn) / k2) * dn
            + np.exp(-(ds * ds) / k2) * ds
            + np.exp(-(de * de) / k2) * de
            + np.exp(-(dw * dw) / k2) * dw
        )
    return u


def _nlm(img, h=0.05, patch_size=5, patch_distance=5):
    return denoise_nl_means(img, h=float(h), patch_size=int(patch_size), patch_distance=int(patch_distance),
                            fast_mode=True, preserve_range=True)


_DISPATCH = {
    "gaussian": _gaussian,
    "median": _median,
    "bilateral": _bilateral,
    "anisotropic": perona_malik,
    "nlm": _nlm,
}


def denoise(img: np.ndarray, method: str, **params) -> np.ndarray:
    """Denoise a float32 [0, 1] grayscale image with the given method. Returns float32 in [0, 1]."""
    if method not in _DISPATCH:
        raise ValueError(f"unknown denoise method {method!r}; choose from {METHODS}")
    img = np.ascontiguousarray(img, dtype=np.float32)
    kwargs = {**DEFAULTS[method], **params}
    out = _DISPATCH[method](img, **kwargs)
    return np.clip(out, 0.0, 1.0).astype(np.float32)
