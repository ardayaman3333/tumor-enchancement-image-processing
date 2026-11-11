import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src import interface, m1_denoise, m2_contrast, m3_morph, pipeline  # noqa: E402


def _record(n=160, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.ogrid[:n, :n]
    head = (y - n // 2) ** 2 + (x - n // 2) ** 2 <= (n // 2 - 8) ** 2
    mask = (y - 70) ** 2 + (x - 90) ** 2 <= 14 ** 2
    img = np.zeros((n, n), np.float32)
    img[head] = 0.35
    img[mask] = 0.6
    img = np.clip(img + 0.03 * rng.standard_normal((n, n)) * head, 0, 1).astype(np.float32)
    return {"id": "1", "pid": "P1", "label": 2, "image": img, "mask": mask}


@pytest.fixture
def cfg():
    return {
        "m1": {"on": True, "method": "gaussian", "params": {"sigma": 1.0}},
        "m2": {"on": True, "method": "clahe", "params": {"clip_limit": 2, "tile_grid": 4}},
        "m3": {"on": True, "method": "tophat", "params": {"se_radius": 5}},
        "segment": {"method": "otsu", "params": {}},
        "clean": {"open_radius": 1, "close_radius": 1, "min_area": 10},
    }


def test_render_returns_images_and_metrics(cfg):
    rec = _record()
    res = interface.render(rec, cfg)
    im = res["images"]
    assert set(im) == {"original", "processed", "difference", "gt", "pred"}
    assert im["processed"].shape == rec["image"].shape and im["processed"].dtype == np.float32
    assert np.allclose(im["difference"], im["processed"] - rec["image"])
    assert im["pred"].dtype == bool
    assert set(res["metrics"]) == {"cnr", "tumor_contrast", "boundary_sharpness", "ssim_vs_original", "roi_dice"}
    for values in res["metrics"].values():
        assert np.isfinite(values["original"]) and np.isfinite(values["processed"])
    assert 0.0 <= res["metrics"]["roi_dice"]["processed"] <= 1.0
    assert res["metrics"]["ssim_vs_original"]["processed"] < 1.0


def test_render_with_everything_off_is_the_identity(cfg):
    rec = _record()
    res = interface.render(rec, pipeline.make_cfg(cfg, False, False, False))
    assert np.array_equal(res["images"]["processed"], rec["image"])
    assert res["images"]["pred"] is None and "roi_dice" not in res["metrics"]
    assert res["metrics"]["ssim_vs_original"]["processed"] == pytest.approx(1.0)
    assert res["metrics"]["cnr"]["processed"] == pytest.approx(res["metrics"]["cnr"]["original"])


def test_render_cache_reuses_module1_output(cfg):
    rec = _record()
    cache = {}
    first = interface.render(rec, cfg, cache)
    assert cache["m1_out"] is first["stages"]["denoised"]
    cfg2 = pipeline.make_cfg(cfg, True, True, True)
    cfg2["m2"]["params"] = {"clip_limit": 4, "tile_grid": 4}
    second = interface.render(rec, cfg2, cache)
    assert second["stages"]["denoised"] is first["stages"]["denoised"]       # reused, not recomputed
    assert np.array_equal(second["images"]["processed"], interface.render(rec, cfg2)["images"]["processed"])
    cfg3 = pipeline.make_cfg(cfg2, True, True, True)
    cfg3["m1"]["params"] = {"sigma": 2.0}
    third = interface.render(rec, cfg3, cache)
    assert not np.array_equal(third["stages"]["denoised"], first["stages"]["denoised"])


def test_param_specs_follow_the_param_grids():
    for stage, mod in (("m1", m1_denoise), ("m2", m2_contrast), ("m3", m3_morph)):
        for method in mod.METHODS:
            specs = interface.param_specs(stage, method)
            assert [s["name"] for s in specs] == list(mod.PARAM_GRIDS[method])
            for s in specs:
                values = mod.PARAM_GRIDS[method][s["name"]]
                if s["kind"] == "choice":
                    assert s["value"] in s["options"]
                else:
                    assert s["min"] == min(values) and s["max"] == max(values)
                    assert s["min"] <= s["value"] <= s["max"] and s["step"] > 0
    ksize = interface.param_specs("m1", "median")[0]
    assert ksize["kind"] == "int" and ksize["step"] == 2          # only odd kernel sizes
    assert interface.param_specs("m3", "multiscale_tophat")[0]["kind"] == "choice"
    assert interface.param_specs("m2", "he") == []


def test_figure_table_and_save(cfg, tmp_path):
    res = interface.render(_record(), cfg)
    fig = interface.build_figure(res, "test", draw_gt=True, draw_pred=True)
    assert len(fig.axes) >= 4
    path = interface.save_view(fig, tmp_path, "view.png")
    assert path.exists() and path.stat().st_size > 10_000
    html = interface.metrics_table_html(res["metrics"])
    assert "CNR" in html and "ROI Dice" in html and html.count("<tr") == 6


def test_launch_panel_builds_and_reacts(cfg, tmp_path, monkeypatch):
    pytest.importorskip("ipywidgets")
    monkeypatch.setattr(interface, "default_cfg", lambda results_dir=None: cfg)
    rec = _record()
    panel = interface.launch_panel([rec], ["1"], results_dir=tmp_path)
    header, columns, out, table = panel.children
    assert "CNR" in table.value
    before = table.value
    m2_column = columns.children[1]
    m2_column.children[1].value = "gamma"                 # change the Module 2 method
    assert [w.description for w in m2_column.children[2].children] == ["gamma"]
    assert table.value != before
    m2_column.children[0].value = False                   # switch Module 2 off
    header.children[3].click()                            # save button
    assert list(tmp_path.glob("panel_slice1_*.png"))
