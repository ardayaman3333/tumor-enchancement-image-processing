"""
Module 1 - Preprocessing and Noise Reduction
Image Processing Project, Topic 1: Enhancement of Tumor Regions in Medical Images
Owner: Emir Mehmet Kavalci (240610049)

Reusable code for Module 1. The notebook imports this file; the group can also
import it (e.g. `from module1_denoising import load_slice, denoise, cnr`).

Contents
  1. Data loading (Figshare brain tumor dataset, MATLAB v7.3 .mat files)
  2. Common test set (patient-wise split, balanced over tumor types)
  3. Synthetic noise (Gaussian, Rician)
  4. Five classical denoising filters
  5. Metrics (PSNR, SSIM, tumor-ROI SSIM, CNR, edge retention, runtime)
  6. Parallel experiment workers
  7. denoise(): the selected filter, ready for Module 2
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.restoration import denoise_nl_means

LABELS = {1: "meningioma", 2: "glioma", 3: "pituitary"}

# --------------------------------------------------------------------------
# 1. Data loading
# --------------------------------------------------------------------------

def list_mat_files(data_dir) -> list[Path]:
    """All slice files (1.mat ... 3064.mat) under data_dir, searched recursively."""
    files = [p for p in Path(data_dir).rglob("*.mat") if p.stem.isdigit()]
    return sorted(files, key=lambda p: int(p.stem))


def _read_pid(d) -> str:
    raw = np.array(d["PID"]).flatten()
    return "".join(chr(int(c)) for c in raw).strip()


def build_index(data_dir, cache_csv=None) -> pd.DataFrame:
    """Table of every slice: id, path, label, tumor type, patient id."""
    if cache_csv is not None and Path(cache_csv).exists():
        return pd.read_csv(cache_csv)
    rows = []
    for p in list_mat_files(data_dir):
        with h5py.File(p, "r") as f:
            d = f["cjdata"]
            label = int(np.array(d["label"]).flatten()[0])
            pid = _read_pid(d)
        rows.append({"id": int(p.stem), "path": str(p), "label": label,
                     "tumor_type": LABELS[label], "pid": pid})
    df = pd.DataFrame(rows)
    if cache_csv is not None:
        Path(cache_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_csv, index=False)
    return df


def normalize(img: np.ndarray, p_lo=0.5, p_hi=99.5) -> np.ndarray:
    """Percentile min-max normalisation to [0, 1] (float32)."""
    lo, hi = np.percentile(img, (p_lo, p_hi))
    return np.clip((img - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)


def load_slice(path):
    """Returns (image in [0,1] float32, tumor mask bool, label int)."""
    with h5py.File(path, "r") as f:
        d = f["cjdata"]
        img = np.array(d["image"]).T.astype(np.float32)   # MATLAB stores column-major
        mask = np.array(d["tumorMask"]).T.astype(bool)
        label = int(np.array(d["label"]).flatten()[0])
    return normalize(img), mask, label


# --------------------------------------------------------------------------
# 2. Common test set
# --------------------------------------------------------------------------

def make_split(index: pd.DataFrame, n_test_per_class=50, n_tune_per_class=10,
               tune_patient_frac=0.2, max_per_patient=2, seed=42):
    """Patient-wise split: tuning and test slices never share a patient.
    Returns (tune_df, test_df), each balanced over the three tumor types."""
    rng = np.random.default_rng(seed)
    pids = index["pid"].unique()
    rng.shuffle(pids)
    n_tune_pat = max(1, int(len(pids) * tune_patient_frac))
    tune_pids = set(pids[:n_tune_pat])

    def sample(pool, n):
        out = []
        for lab in sorted(pool["label"].unique()):
            sub = pool[pool["label"] == lab].sample(frac=1, random_state=seed)
            sub = sub.groupby("pid", group_keys=False).head(max_per_patient)
            out.append(sub.head(n))
        return pd.concat(out).sort_values("id").reset_index(drop=True)

    tune = sample(index[index["pid"].isin(tune_pids)], n_tune_per_class)
    test = sample(index[~index["pid"].isin(tune_pids)], n_test_per_class)
    return tune, test


# --------------------------------------------------------------------------
# 3. Synthetic noise
# --------------------------------------------------------------------------

def add_gaussian(img, sigma, rng):
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 1).astype(np.float32)


def add_rician(img, sigma, rng):
    """MRI magnitude noise: |(x + n1) + i*n2|, n1, n2 ~ N(0, sigma^2)."""
    n1 = rng.normal(0, sigma, img.shape)
    n2 = rng.normal(0, sigma, img.shape)
    return np.clip(np.sqrt((img + n1) ** 2 + n2 ** 2), 0, 1).astype(np.float32)


NOISE_FUNCS = {"gaussian": add_gaussian, "rician": add_rician}


def make_noisy(img, noise_type, sigma, slice_id, seed=42):
    """Deterministic: the same slice always gets the same noise."""
    t = list(NOISE_FUNCS).index(noise_type)
    rng = np.random.default_rng([seed, int(slice_id), t, int(round(sigma * 1000))])
    return NOISE_FUNCS[noise_type](img, sigma, rng)


def estimate_sigma(img) -> float:
    """Fast noise standard deviation estimate (Immerkaer, 1996): the image is
    convolved with a Laplacian-difference kernel that removes smooth structure,
    leaving mostly noise. No extra packages needed."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    h, w = img.shape
    r = np.abs(cv2.filter2D(img.astype(np.float32), -1, k)[1:-1, 1:-1]).sum()
    return float(r * np.sqrt(np.pi / 2) / (6 * (w - 2) * (h - 2)))


# --------------------------------------------------------------------------
# 4. Filters  (all: f(img in [0,1], **params) -> img in [0,1])
# --------------------------------------------------------------------------

def gaussian_filter(img, sigma=1.0):
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)


def median_filter(img, size=3):
    return ndi.median_filter(img, size=size)


def bilateral_filter(img, sigma_color=0.1, sigma_space=3.0):
    # d=0 -> neighbourhood size computed from sigma_space
    return cv2.bilateralFilter(img.astype(np.float32), 0, sigma_color, sigma_space)


def perona_malik(img, kappa=0.05, n_iter=15, gamma=0.2):
    """Anisotropic diffusion (Perona & Malik, 1990), exponential conduction.
    The conduction coefficient c = exp(-(grad/kappa)^2) is ~1 in flat tissue
    (strong smoothing) and ~0 across strong edges such as the tumor boundary
    (no smoothing). gamma <= 0.25 keeps the 4-neighbour scheme stable."""
    u = img.astype(np.float32).copy()
    for _ in range(n_iter):
        p = np.pad(u, 1, mode="edge")
        dn = p[:-2, 1:-1] - u
        ds = p[2:, 1:-1] - u
        de = p[1:-1, 2:] - u
        dw = p[1:-1, :-2] - u
        u += gamma * (np.exp(-(dn / kappa) ** 2) * dn + np.exp(-(ds / kappa) ** 2) * ds
                      + np.exp(-(de / kappa) ** 2) * de + np.exp(-(dw / kappa) ** 2) * dw)
    return np.clip(u, 0, 1)


def nlm_filter(img, h_factor=0.8, patch_size=5, patch_distance=6):
    """Non-local means (Buades et al., 2005). The noise level is estimated
    from the image itself, so the filter also works on real slices."""
    sig = float(estimate_sigma(img))
    return denoise_nl_means(img, h=h_factor * sig, sigma=sig, patch_size=patch_size,
                            patch_distance=patch_distance, fast_mode=True,
                            preserve_range=True).astype(np.float32)


FILTERS = {
    "Gaussian": gaussian_filter,
    "Median": median_filter,
    "Bilateral": bilateral_filter,
    "Perona-Malik": perona_malik,
    "NLM": nlm_filter,
}

PARAM_GRID = {
    "Gaussian": [{"sigma": s} for s in (0.5, 0.8, 1.2, 1.6, 2.0, 2.5)],
    "Median": [{"size": k} for k in (3, 5, 7, 9)],
    "Bilateral": [{"sigma_color": c, "sigma_space": s}
                  for c in (0.05, 0.1, 0.2, 0.4) for s in (1.5, 3.0)],
    "Perona-Malik": [{"kappa": k, "n_iter": n}
                     for k in (0.02, 0.05, 0.1, 0.2) for n in (10, 25)],
    "NLM": [{"h_factor": h} for h in (0.6, 0.8, 1.0, 1.3, 1.6, 2.0)],
}


def apply_filter(name, img, **params):
    return FILTERS[name](img, **params)


# --------------------------------------------------------------------------
# 5. Metrics
# --------------------------------------------------------------------------

def ring_mask(mask, ring=10):
    """Background ring around the tumor: dilate the mask by `ring` px, remove the tumor."""
    return ndi.binary_dilation(mask, iterations=ring) & ~mask


def cnr(img, mask, ring=10):
    """Contrast-to-noise ratio: |mean_T - mean_B| / std_B."""
    bg = ring_mask(mask, ring)
    return float(abs(img[mask].mean() - img[bg].mean()) / (img[bg].std() + 1e-8))


def contrast(img, mask, ring=10):
    """Tumor-background contrast: |mean_T - mean_B|."""
    bg = ring_mask(mask, ring)
    return float(abs(img[mask].mean() - img[bg].mean()))


def boundary_sharpness(img, mask):
    """Mean Sobel gradient magnitude on the tumor contour."""
    edge = mask ^ ndi.binary_erosion(mask)
    g = np.hypot(ndi.sobel(img, 0), ndi.sobel(img, 1))
    return float(g[edge].mean())


def all_metrics(out, ref, mask, ring=10):
    """Metrics of a filtered image `out` against the clean reference `ref`."""
    ssim_val, ssim_map = structural_similarity(ref, out, data_range=1.0, full=True)
    roi = ndi.binary_dilation(mask, iterations=ring)
    return {
        "psnr": float(peak_signal_noise_ratio(ref, out, data_range=1.0)),
        "ssim": float(ssim_val),
        "ssim_roi": float(ssim_map[roi].mean()),
        "cnr": cnr(out, mask, ring),
        "edge_ret": boundary_sharpness(out, mask) / (boundary_sharpness(ref, mask) + 1e-8),
    }


def tumor_stats(img, mask, ring=10):
    """Slice properties used to explain failure cases."""
    return {"tumor_area": int(mask.sum()), "clean_cnr": cnr(img, mask, ring),
            "clean_contrast": contrast(img, mask, ring)}


# --------------------------------------------------------------------------
# 6. Experiment workers (module-level so they work with multiprocessing on Windows)
# --------------------------------------------------------------------------

def tune_worker(task):
    """One tuning slice: every filter x every grid point x every noise condition."""
    path, sid, conditions, seed = task
    img, mask, _ = load_slice(path)
    rows = []
    for ntype, sigma in conditions:
        noisy = make_noisy(img, ntype, sigma, sid, seed)
        sig_est = estimate_sigma(noisy)
        for name, grid in PARAM_GRID.items():
            for params in grid:
                out = apply_filter(name, noisy, **params)
                rows.append({"id": sid, "noise": ntype, "sigma": sigma, "method": name,
                             "params": json.dumps(params), "sigma_est": sig_est,
                             "ssim": float(structural_similarity(img, out, data_range=1.0)),
                             "psnr": float(peak_signal_noise_ratio(img, out, data_range=1.0))})
    return rows


def eval_worker(task):
    """One test slice: noisy baseline + every filter with its tuned parameters."""
    path, sid, conditions, best_params, ring, seed = task
    img, mask, label = load_slice(path)
    base = {"id": sid, "tumor_type": LABELS[label], **tumor_stats(img, mask, ring)}
    rows = []
    for ntype, sigma in conditions:
        noisy = make_noisy(img, ntype, sigma, sid, seed)
        rows.append({**base, "noise": ntype, "sigma": sigma, "method": "Noisy (no filter)",
                     "time_s": 0.0, **all_metrics(noisy, img, mask, ring)})
        for name in FILTERS:
            params = best_params[f"{ntype}|{sigma}"][name]
            t0 = time.perf_counter()
            out = apply_filter(name, noisy, **params)
            dt = time.perf_counter() - t0
            rows.append({**base, "noise": ntype, "sigma": sigma, "method": name,
                         "time_s": dt, **all_metrics(out, img, mask, ring)})
    return rows


def real_worker(task):
    """Original slices (no synthetic noise): does filtering raise CNR, and how
    much boundary sharpness is lost? Reference = the original slice."""
    path, sid, best_params, sigma_map, ring = task
    img, mask, label = load_slice(path)
    params_for = params_for_sigma(best_params, estimate_sigma(img), sigma_map)
    rows = [{"id": sid, "tumor_type": LABELS[label], "method": "Original",
             "cnr": cnr(img, mask, ring), "edge_ret": 1.0}]
    for name in FILTERS:
        out = apply_filter(name, img, **params_for[name])
        rows.append({"id": sid, "tumor_type": LABELS[label], "method": name,
                     "cnr": cnr(out, mask, ring),
                     "edge_ret": boundary_sharpness(out, mask) / (boundary_sharpness(img, mask) + 1e-8)})
    return rows


def run_parallel(worker, tasks, n_jobs=1, desc=""):
    """Runs worker over tasks, flattening the returned row lists."""
    rows = []
    if n_jobs <= 1:
        for i, t in enumerate(tasks, 1):
            rows += worker(t)
            if i % 10 == 0 or i == len(tasks):
                print(f"\r{desc} {i}/{len(tasks)}", end="", flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            for i, r in enumerate(ex.map(worker, tasks, chunksize=1), 1):
                rows += r
                if i % 10 == 0 or i == len(tasks):
                    print(f"\r{desc} {i}/{len(tasks)}", end="", flush=True)
    print()
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 7. Hand-over to Module 2
# --------------------------------------------------------------------------

def params_for_sigma(best_params: dict, sigma_est: float, sigma_map: dict | None = None,
                     noise_type="rician") -> dict:
    """Tuned parameters of the noise condition whose *estimated* sigma (measured
    on the tuning slices, `sigma_map`) is closest to `sigma_est`. Comparing
    estimate with estimate avoids the bias of the estimator on clipped images."""
    keys = [k for k in best_params if k.startswith(noise_type + "|")]
    ref = (lambda k: sigma_map[k]) if sigma_map else (lambda k: float(k.split("|")[1]))
    return best_params[min(keys, key=lambda k: abs(ref(k) - sigma_est))]


def denoise(img, config_path="outputs/module1/best_config.json", method=None):
    """Module 1 output for Module 2.

    img: 2D float image in [0, 1] (use load_slice). The noise level is estimated
    from the image and the parameters tuned for the nearest (Rician) noise level
    are used. method=None -> the method selected in best_config.json."""
    cfg = json.loads(Path(config_path).read_text())
    method = method or cfg["selected_method"]
    params = params_for_sigma(cfg["best_params"], estimate_sigma(img), cfg.get("sigma_est"))[method]
    return apply_filter(method, img, **params)
