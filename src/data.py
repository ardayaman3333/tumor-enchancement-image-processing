"""Data loading, resizing, patient-wise split and synthetic noise (SPEC sections 3 and 6).

Dataset: J. Cheng, "brain tumor dataset", Figshare, doi 10.6084/m9.figshare.1512427 (CC BY 4.0).
Each .mat file (MATLAB v7.3 / HDF5) holds a struct ``cjdata`` with fields
``label`` (1 meningioma, 2 glioma, 3 pituitary), ``PID``, ``image``, ``tumorBorder``, ``tumorMask``.

Public API (contract):
    load_dataset(root) -> list[dict]  keys: id, pid, label, image, mask
    make_split(records, seed=42, ratios=(0.7, 0.15, 0.15)) -> {"train": [...], "val": [...], "test": [...]}
    add_noise(img, sigma, kind="gaussian", rng=None) -> img
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import h5py
import numpy as np

SEED = 42
SIZE = 512
LABEL_NAMES = {1: "meningioma", 2: "glioma", 3: "pituitary"}
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = REPO_ROOT / "data" / "raw"
DEFAULT_SPLIT = REPO_ROOT / "data" / "split.json"


# --------------------------------------------------------------------------- loading
def normalize(image: np.ndarray) -> np.ndarray:
    """Min-max normalize to float32 in [0, 1]. A constant image becomes all zeros."""
    image = np.asarray(image, dtype=np.float32)
    lo, hi = float(image.min()), float(image.max())
    if hi <= lo:
        return np.zeros_like(image, dtype=np.float32)
    return ((image - lo) / (hi - lo)).astype(np.float32)


def resize_image(image: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Bilinear resize of a float image to (size, size)."""
    if image.shape == (size, size):
        return image
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)


def resize_mask(mask: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Nearest-neighbour resize of a bool mask to (size, size)."""
    if mask.shape == (size, size):
        return mask.astype(bool)
    out = cv2.resize(mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    return out.astype(bool)


def _read_meta(group) -> tuple[str, int]:
    pid = "".join(chr(int(c)) for c in group["PID"][()].ravel())
    label = int(group["label"][()].ravel()[0])
    return pid, label


def load_record(path, with_images: bool = True) -> dict:
    """Load one .mat file. MATLAB stores arrays column-major, so image and mask are transposed."""
    path = Path(path)
    with h5py.File(path, "r") as f:
        g = f["cjdata"]
        pid, label = _read_meta(g)
        rec = {"id": path.stem, "pid": pid, "label": label}
        if with_images:
            image = g["image"][()].T
            mask = g["tumorMask"][()].T
            rec["image"] = resize_image(normalize(image)).clip(0.0, 1.0).astype(np.float32)
            rec["mask"] = resize_mask(mask > 0)
    return rec


def list_ids(root=DEFAULT_RAW) -> list[str]:
    """All slice ids in root, sorted numerically."""
    return [p.stem for p in sorted(Path(root).glob("*.mat"), key=lambda p: int(p.stem))]


def load_dataset(root=DEFAULT_RAW, ids=None, with_images: bool = True) -> list[dict]:
    """Load the dataset as a list of records.

    ids: optional list of slice ids to load (default: every file in root).
    with_images=False returns only id, pid and label (fast; enough for make_split).
    """
    root = Path(root)
    if ids is None:
        ids = list_ids(root)
    if not ids:
        raise FileNotFoundError(f"No .mat files found in {root}. Run scripts/download_data.py first.")
    return [load_record(root / f"{i}.mat", with_images=with_images) for i in ids]


# --------------------------------------------------------------------------- split
def make_split(records, seed: int = SEED, ratios=(0.7, 0.15, 0.15)) -> dict:
    """Patient-wise split, roughly balanced by tumor type.

    Patients are grouped by their (single) label, shuffled with the seed, and assigned
    to train / val / test so that each split receives about the requested share of
    that label's SLICES. No PID can appear in two splits.
    """
    assert abs(sum(ratios) - 1.0) < 1e-6
    by_pid: dict[str, list[dict]] = {}
    for r in records:
        by_pid.setdefault(r["pid"], []).append(r)

    by_label: dict[int, list[str]] = {}
    for pid, recs in by_pid.items():
        labels = [r["label"] for r in recs]
        major = max(sorted(set(labels)), key=labels.count)
        by_label.setdefault(major, []).append(pid)

    rng = np.random.default_rng(seed)
    names = ("train", "val", "test")
    split = {n: [] for n in names}
    for label in sorted(by_label):
        pids = sorted(by_label[label])
        rng.shuffle(pids)
        total = sum(len(by_pid[p]) for p in pids)
        bounds = np.cumsum(ratios) * total
        done = 0
        for pid in pids:
            n = len(by_pid[pid])
            # assign by the midpoint of the patient's slice block
            mid = done + n / 2.0
            k = int(np.searchsorted(bounds, mid, side="right"))
            k = min(k, len(names) - 1)
            split[names[k]].extend(r["id"] for r in by_pid[pid])
            done += n
    for n in names:
        split[n] = sorted(split[n], key=lambda s: (len(s), s))
    assert_no_pid_overlap(records, split)
    return split


def assert_no_pid_overlap(records, split) -> None:
    pid_of = {r["id"]: r["pid"] for r in records}
    seen: dict[str, str] = {}
    for name, ids in split.items():
        for i in ids:
            pid = pid_of[i]
            if seen.setdefault(pid, name) != name:
                raise AssertionError(f"PID {pid} appears in both {seen[pid]} and {name}")


def save_split(split, path=DEFAULT_SPLIT) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(split, f)


def load_split(path=DEFAULT_SPLIT) -> dict:
    with open(path) as f:
        return json.load(f)


def subset_ids(ids, n: int, seed: int = SEED) -> list[str]:
    """Reproducible random subset of n ids (all ids if n is None or >= len)."""
    ids = list(ids)
    if n is None or n >= len(ids):
        return ids
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(ids), size=n, replace=False)
    return [ids[i] for i in sorted(pick)]


# --------------------------------------------------------------------------- noise
NOISE_SIGMAS = (5, 10, 20)
NOISE_KINDS = ("gaussian", "rician")


def noise_rng(slice_id, sigma, kind, seed: int = SEED) -> np.random.Generator:
    """Deterministic generator for one (slice, sigma, kind) so every method sees the same noise."""
    return np.random.default_rng([seed, int(slice_id), int(sigma), NOISE_KINDS.index(kind)])


def add_noise(img: np.ndarray, sigma: float, kind: str = "gaussian", rng=None) -> np.ndarray:
    """Add synthetic noise. sigma is on the 0-255 scale (sigma/255 in [0, 1] units).

    gaussian: x + n,  n ~ N(0, s)
    rician:   sqrt((x + n1)^2 + n2^2),  n1, n2 ~ N(0, s)
    The result is clipped to [0, 1] and returned as float32.
    """
    if rng is None:
        rng = np.random.default_rng(SEED)
    s = float(sigma) / 255.0
    img = np.asarray(img, dtype=np.float32)
    if kind == "gaussian":
        out = img + rng.normal(0.0, s, img.shape)
    elif kind == "rician":
        n1 = rng.normal(0.0, s, img.shape)
        n2 = rng.normal(0.0, s, img.shape)
        out = np.sqrt((img + n1) ** 2 + n2 ** 2)
    else:
        raise ValueError(f"unknown noise kind: {kind!r}")
    return np.clip(out, 0.0, 1.0).astype(np.float32)
