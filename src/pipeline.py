"""Full classical pipeline: M1 (denoise) -> M2 (contrast) -> M3 (morphology + threshold + clean-up).

Public API (contract, SPEC section 6):
    load_best_params(results_dir) -> dict
    run(img, cfg) -> dict with keys 'denoised', 'contrast', 'morph', 'mask'

cfg layout (every stage can be switched off with "on": False):
    {"m1": {"on": True, "method": "nlm",      "params": {...}},
     "m2": {"on": True, "method": "gamma",    "params": {...}},
     "m3": {"on": True, "method": "gradient", "params": {...}},
     "segment": {"method": "otsu", "params": {}},
     "clean": {"open_radius": 2, "close_radius": 3, "min_area": 50}}
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from . import m1_denoise, m2_contrast, m3_morph

DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / "results"
DEFAULT_CLEAN = {"open_radius": 2, "close_radius": 3, "min_area": 50}
STAGES = ("m1", "m2", "m3")


def load_best_params(results_dir=DEFAULT_RESULTS) -> dict:
    """Read results/best_params_m1/m2/m3.json and return a ready-to-use cfg (all stages on)."""
    results_dir = Path(results_dir)
    cfg = {}
    for stage in STAGES:
        with open(results_dir / f"best_params_{stage}.json") as f:
            best = json.load(f)
        cfg[stage] = {"on": True, "method": best["best_method"], "params": dict(best["best_params"])}
        if stage == "m3":
            cfg["segment"] = dict(best.get("segmentation", {"method": "otsu", "params": {}}))
    cfg.setdefault("segment", {"method": "otsu", "params": {}})
    cfg["clean"] = dict(DEFAULT_CLEAN)
    return cfg


def make_cfg(best: dict, m1: bool = True, m2: bool = True, m3: bool = True) -> dict:
    """Copy of a cfg with the given stages switched on or off."""
    cfg = copy.deepcopy(best)
    for stage, on in zip(STAGES, (m1, m2, m3)):
        cfg[stage]["on"] = bool(on)
    return cfg


def seg_fn(cfg: dict):
    """Segmentation function (threshold + clean_mask) described by cfg; usable with metrics.roi_dice."""
    seg = cfg.get("segment", {"method": "otsu", "params": {}})
    clean = cfg.get("clean", DEFAULT_CLEAN)

    def fn(x):
        return m3_morph.clean_mask(m3_morph.segment(x, seg.get("method", "otsu"), **seg.get("params", {})), **clean)

    return fn


def _stage_on(cfg: dict, stage: str) -> bool:
    return bool(cfg.get(stage, {}).get("on", False))


def run(img: np.ndarray, cfg: dict) -> dict:
    """Run the pipeline on one float32 [0, 1] slice.

    Returns the output of every stage (a disabled stage passes its input through unchanged) and
    the whole-slice binary mask from thresholding the final image:
        'denoised'  after M1,  'contrast'  after M2,  'morph'  after M3 enhancement,
        'mask'      segment(morph) followed by clean_mask (bool).
    """
    img = np.ascontiguousarray(img, dtype=np.float32)
    out = {}
    cur = img
    if _stage_on(cfg, "m1"):
        cur = m1_denoise.denoise(cur, cfg["m1"]["method"], **cfg["m1"].get("params", {}))
    out["denoised"] = cur
    if _stage_on(cfg, "m2"):
        cur = m2_contrast.enhance(cur, cfg["m2"]["method"], **cfg["m2"].get("params", {}))
    out["contrast"] = cur
    if _stage_on(cfg, "m3"):
        cur = m3_morph.enhance(cur, cfg["m3"]["method"], **cfg["m3"].get("params", {}))
    out["morph"] = cur
    out["mask"] = seg_fn(cfg)(cur)
    return out
