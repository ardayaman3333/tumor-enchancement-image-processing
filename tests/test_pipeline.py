import json

import numpy as np
import pytest

from src import pipeline


def _synthetic(n=128, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.ogrid[:n, :n]
    img = np.full((n, n), 0.3, np.float32)
    img[(y - 64) ** 2 + (x - 64) ** 2 <= 18 ** 2] = 0.6
    img[20:24, 20:24] = 0.9
    return np.clip(img + 0.03 * rng.standard_normal((n, n)), 0, 1).astype(np.float32)


@pytest.fixture
def cfg():
    return {
        "m1": {"on": True, "method": "gaussian", "params": {"sigma": 1.0}},
        "m2": {"on": True, "method": "gamma", "params": {"gamma": 0.7}},
        "m3": {"on": True, "method": "tophat", "params": {"se_radius": 5}},
        "segment": {"method": "otsu", "params": {}},
        "clean": {"open_radius": 1, "close_radius": 1, "min_area": 10},
    }


def test_all_stages_off_returns_the_input(cfg):
    img = _synthetic()
    out = pipeline.run(img, pipeline.make_cfg(cfg, False, False, False))
    for key in ("denoised", "contrast", "morph"):
        assert np.array_equal(out[key], img)
    assert out["mask"].dtype == bool and out["mask"].shape == img.shape


def test_each_switch_changes_the_output(cfg):
    img = _synthetic()
    off = pipeline.run(img, pipeline.make_cfg(cfg, False, False, False))["morph"]
    only = {s: pipeline.run(img, pipeline.make_cfg(cfg, s == "m1", s == "m2", s == "m3"))["morph"]
            for s in pipeline.STAGES}
    for stage, out in only.items():
        assert not np.allclose(out, off), stage
    assert not np.allclose(only["m1"], only["m2"])
    assert not np.allclose(only["m2"], only["m3"])


def test_stage_outputs_are_chained(cfg):
    img = _synthetic()
    full = pipeline.run(img, cfg)
    m1_only = pipeline.run(img, pipeline.make_cfg(cfg, True, False, False))
    m12 = pipeline.run(img, pipeline.make_cfg(cfg, True, True, False))
    assert np.array_equal(full["denoised"], m1_only["denoised"])
    assert np.array_equal(full["contrast"], m12["contrast"])
    assert np.array_equal(m1_only["contrast"], m1_only["denoised"])
    assert not np.array_equal(full["morph"], full["contrast"])
    for key in ("denoised", "contrast", "morph"):
        assert full[key].dtype == np.float32 and 0.0 <= full[key].min() and full[key].max() <= 1.0


def test_make_cfg_does_not_mutate(cfg):
    pipeline.make_cfg(cfg, False, False, False)
    assert all(cfg[s]["on"] for s in pipeline.STAGES)


def test_mask_finds_the_bright_disk(cfg):
    img = _synthetic()
    mask = pipeline.run(img, pipeline.make_cfg(cfg, True, False, False))["mask"]
    assert mask[64, 64] and not mask[5, 100]


def test_load_best_params(tmp_path):
    for stage, method, params in (("m1", "median", {"ksize": 3}), ("m2", "gamma", {"gamma": 1.5}),
                                  ("m3", "gradient", {"se_radius": 2, "alpha": 0.4})):
        payload = {"best_method": method, "best_params": params}
        if stage == "m3":
            payload["segmentation"] = {"method": "otsu", "params": {}}
        (tmp_path / f"best_params_{stage}.json").write_text(json.dumps(payload))
    cfg = pipeline.load_best_params(tmp_path)
    assert cfg["m1"] == {"on": True, "method": "median", "params": {"ksize": 3}}
    assert cfg["m3"]["method"] == "gradient" and cfg["segment"]["method"] == "otsu"
    out = pipeline.run(_synthetic(), cfg)
    assert set(out) == {"denoised", "contrast", "morph", "mask"}
