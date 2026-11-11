"""Module 4: interactive side-by-side comparison panel (SPEC section 9).

Public API (contract):
    launch_panel(records, test_ids) -> displays the ipywidgets panel in the notebook

The logic is separated from the widgets so it can be tested without a notebook:
    render(record, cfg) -> {"images": {...}, "metrics": {...}}     pure function
    param_specs(module, method) -> slider descriptions read from the module's PARAM_GRIDS
    build_figure(result, ...) -> matplotlib Figure with the four views
"""
from __future__ import annotations

import math
from functools import reduce
from pathlib import Path

import numpy as np

from . import data, m1_denoise, m2_contrast, m3_morph, metrics as M, pipeline

MODULES = {"m1": m1_denoise, "m2": m2_contrast, "m3": m3_morph}
MODULE_TITLES = {"m1": "Module 1: denoise", "m2": "Module 2: contrast", "m3": "Module 3: morphology"}
GT_COLOR = "#00e5ff"
PRED_COLOR = "#ffb000"
DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / "results"


# --------------------------------------------------------------------------- pure logic
def default_cfg(results_dir=DEFAULT_RESULTS) -> dict:
    """Tuned parameters from results/ if they exist, otherwise each module's DEFAULTS."""
    try:
        return pipeline.load_best_params(results_dir)
    except (FileNotFoundError, KeyError):
        return {
            "m1": {"on": True, "method": "bilateral", "params": dict(m1_denoise.DEFAULTS["bilateral"])},
            "m2": {"on": True, "method": "clahe", "params": dict(m2_contrast.DEFAULTS["clahe"])},
            "m3": {"on": True, "method": "tophat", "params": dict(m3_morph.DEFAULTS["tophat"])},
            "segment": {"method": "otsu", "params": {}},
            "clean": dict(pipeline.DEFAULT_CLEAN),
        }


def _m1_key(record, cfg):
    m1 = cfg.get("m1", {})
    if not m1.get("on"):
        return None
    return record["id"], m1["method"], tuple(sorted((k, str(v)) for k, v in m1.get("params", {}).items()))


def render(record: dict, cfg: dict, cache: dict | None = None) -> dict:
    """Process one slice with cfg and compute the live metrics.

    Returns
        images:  original, processed, difference (processed - original), gt (bool),
                 pred (ROI segmentation, bool, or None when Module 3 is off)
        metrics: {name: {"original": value, "processed": value}} for cnr, tumor_contrast,
                 boundary_sharpness, ssim_vs_original and, when Module 3 is on, roi_dice
        stages:  the pipeline outputs ('denoised', 'contrast', 'morph')
    cache: optional dict; the Module 1 output is reused when only later stages change
           (NLM takes far longer than everything else).
    """
    img = np.asarray(record["image"], dtype=np.float32)
    mask = np.asarray(record["mask"], dtype=bool)

    key = _m1_key(record, cfg)
    if cache is not None and key is not None and cache.get("m1_key") == key:
        rest = pipeline.make_cfg(cfg, False, cfg["m2"]["on"], cfg["m3"]["on"])
        stages = pipeline.run(cache["m1_out"], rest)
        stages["denoised"] = cache["m1_out"]
    else:
        stages = pipeline.run(img, cfg)
        if cache is not None:
            cache["m1_key"], cache["m1_out"] = key, stages["denoised"]
    processed = stages["morph"]

    def row(x):
        return {"cnr": M.cnr(x, mask, original=img),
                "tumor_contrast": M.tumor_contrast(x, mask, original=img),
                "boundary_sharpness": M.boundary_sharpness(x, mask)}

    orig, proc = row(img), row(processed)
    metrics = {name: {"original": orig[name], "processed": proc[name]} for name in orig}
    metrics["ssim_vs_original"] = {"original": 1.0, "processed": M.ssim(img, processed)}

    pred = None
    if cfg.get("m3", {}).get("on"):
        seg = pipeline.seg_fn(cfg)
        pred = M.roi_segment(processed, mask, seg)
        metrics["roi_dice"] = {"original": M.roi_dice(img, mask, seg), "processed": M.dice(pred, mask)}

    return {"images": {"original": img, "processed": processed, "difference": processed - img,
                       "gt": mask, "pred": pred},
            "metrics": metrics,
            "stages": {k: stages[k] for k in ("denoised", "contrast", "morph")}}


def param_specs(module: str, method: str) -> list[dict]:
    """Slider descriptions for a method, read from the module's PARAM_GRIDS (keeps the panel in sync).

    Each spec has name and kind ('int', 'float' or 'choice'); numeric specs have min, max, step
    and value; choice specs (list-valued parameters such as radii) have options and value.
    """
    mod = MODULES[module]
    grid = mod.PARAM_GRIDS.get(method, {})
    defaults = getattr(mod, "DEFAULTS", {}).get(method, {})
    specs = []
    for name, values in grid.items():
        default = defaults.get(name, values[0])
        if any(isinstance(v, (list, tuple)) for v in values):
            options = [list(v) for v in values]
            specs.append({"name": name, "kind": "choice", "options": options,
                          "value": list(default) if list(default) in options else options[0]})
        elif all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in values):
            diffs = [abs(b - a) for a, b in zip(values, values[1:]) if b != a]
            step = reduce(math.gcd, diffs) if diffs else 1
            specs.append({"name": name, "kind": "int", "min": int(min(values)), "max": int(max(values)),
                          "step": int(step), "value": int(default)})
        else:
            lo, hi = float(min(values)), float(max(values))
            step = 10.0 ** math.floor(math.log10((hi - lo) / 20.0)) if hi > lo else 0.01
            specs.append({"name": name, "kind": "float", "min": lo, "max": hi, "step": step,
                          "value": float(min(max(default, lo), hi))})
    return specs


def metrics_table_html(metrics: dict) -> str:
    """Small HTML table: metric, original, processed, change."""
    labels = {"cnr": "CNR", "tumor_contrast": "Tumor contrast", "boundary_sharpness": "Boundary sharpness",
              "ssim_vs_original": "SSIM vs original", "roi_dice": "ROI Dice (Otsu in GT box)"}
    cell = "padding:3px 12px;text-align:right;font-variant-numeric:tabular-nums"
    rows = []
    for name, label in labels.items():
        if name not in metrics:
            continue
        o, p = metrics[name]["original"], metrics[name]["processed"]
        rows.append(f"<tr><td style='padding:3px 12px'>{label}</td><td style='{cell}'>{o:.3f}</td>"
                    f"<td style='{cell}'><b>{p:.3f}</b></td><td style='{cell}'>{p - o:+.3f}</td></tr>")
    head = (f"<tr style='border-bottom:1px solid #c3c2b7'><th style='padding:3px 12px;text-align:left'>Metric</th>"
            f"<th style='{cell}'>Original</th><th style='{cell}'>Processed</th><th style='{cell}'>Change</th></tr>")
    return f"<table style='border-collapse:collapse;font-size:13px'>{head}{''.join(rows)}</table>"


def build_figure(result: dict, title: str = "", draw_gt: bool = True, draw_pred: bool = True):
    """The four views side by side: original, processed, difference image, histogram overlay."""
    from matplotlib.figure import Figure

    im = result["images"]
    fig = Figure(figsize=(15.5, 4.3), dpi=90, facecolor="white")
    axes = fig.subplots(1, 4, gridspec_kw={"width_ratios": [1, 1, 1.08, 1.15]})
    for ax, key, name in zip(axes[:2], ("original", "processed"), ("Original", "Processed")):
        ax.imshow(im[key], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(name, fontsize=10)
    lim = max(float(np.abs(im["difference"]).max()), 1e-3)
    diff = axes[2].imshow(im["difference"], cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    axes[2].set_title("Difference (processed - original)", fontsize=10)
    fig.colorbar(diff, ax=axes[2], fraction=0.046, pad=0.02)
    for ax in axes[:3]:
        ax.set_xticks([])
        ax.set_yticks([])
        if draw_gt and im["gt"].any():
            ax.contour(im["gt"].astype(float), levels=[0.5], colors=[GT_COLOR], linewidths=0.9)
    if draw_pred and im["pred"] is not None and im["pred"].any():
        axes[1].contour(im["pred"].astype(float), levels=[0.5], colors=[PRED_COLOR], linewidths=0.9)

    head = im["original"] > 0
    bins = np.linspace(0, 1, 65)
    axes[3].hist(im["original"][head], bins=bins, color="#898781", alpha=0.55, label="original", density=True)
    axes[3].hist(im["processed"][head], bins=bins, histtype="step", color="#2a78d6", linewidth=1.6,
                 label="processed", density=True)
    axes[3].set_title("Histogram (pixels inside the head)", fontsize=10)
    axes[3].set_xlabel("intensity")
    axes[3].set_ylabel("density")
    axes[3].spines[["top", "right"]].set_visible(False)
    axes[3].legend(frameon=False, fontsize=9)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def save_view(fig, results_dir=DEFAULT_RESULTS, name: str = "panel_view.png") -> Path:
    path = Path(results_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    return path


def describe_cfg(cfg: dict) -> str:
    parts = []
    for stage in pipeline.STAGES:
        s = cfg.get(stage, {})
        if s.get("on"):
            args = ", ".join(f"{k}={v}" for k, v in s.get("params", {}).items())
            parts.append(f"{stage.upper()} {s['method']}({args})")
    return " -> ".join(parts) if parts else "no processing"


# --------------------------------------------------------------------------- widgets
def launch_panel(records, test_ids, results_dir=DEFAULT_RESULTS, root=data.DEFAULT_RAW):
    """Display the comparison panel. records: list of dicts (id, pid, label and optionally image, mask).

    Records without 'image' are loaded lazily from root. Returns the top-level widget.
    """
    import ipywidgets as W
    from IPython.display import display

    by_id = {r["id"]: r for r in records}
    test_ids = [i for i in test_ids if i in by_id]
    start = default_cfg(results_dir)
    state = {"cache": {}, "fig": None, "record": None}

    def get_record(slice_id):
        if state["record"] is None or state["record"]["id"] != slice_id:  # cache the current slice
            rec = by_id[slice_id]
            if "image" not in rec:
                rec = data.load_dataset(root, ids=[slice_id])[0]
            state["record"] = rec
            state["cache"].clear()
        return state["record"]

    slice_dd = W.Dropdown(options=[(f"slice {i} ({data.LABEL_NAMES[by_id[i]['label']]})", i) for i in test_ids],
                          description="Slice", layout=W.Layout(width="290px"))
    gt_cb = W.Checkbox(value=True, description="Draw GT contour", indent=False)
    pred_cb = W.Checkbox(value=True, description="Draw predicted mask (M3)", indent=False)
    save_btn = W.Button(description="Save view as PNG", icon="save")
    status = W.HTML()
    out = W.Output()
    table = W.HTML()

    controls = {}

    def make_param_widgets(stage, method, values=None):
        widgets = {}
        for spec in param_specs(stage, method):
            value = (values or {}).get(spec["name"], spec["value"])
            style = {"description_width": "105px"}
            layout = W.Layout(width="300px")
            if spec["kind"] == "choice":
                value = list(value) if list(value) in spec["options"] else spec["options"][0]
                w = W.Dropdown(options=[(str(o), tuple(o)) for o in spec["options"]], value=tuple(value),
                               description=spec["name"], style=style, layout=layout)
            elif spec["kind"] == "int":
                value = int(min(max(int(value), spec["min"]), spec["max"]))
                w = W.IntSlider(value=value, min=spec["min"], max=spec["max"], step=spec["step"],
                                description=spec["name"], continuous_update=False, style=style, layout=layout)
            else:
                value = float(min(max(float(value), spec["min"]), spec["max"]))
                digits = max(0, -int(math.floor(math.log10(spec["step"]))))
                w = W.FloatSlider(value=value, min=spec["min"], max=spec["max"], step=spec["step"],
                                  description=spec["name"], continuous_update=False,
                                  readout_format=f".{digits}f", style=style, layout=layout)
            w.observe(update, names="value")
            widgets[spec["name"]] = w
        return widgets

    def current_cfg():
        cfg = {"segment": start.get("segment", {"method": "otsu", "params": {}}),
               "clean": start.get("clean", dict(pipeline.DEFAULT_CLEAN))}
        for stage, c in controls.items():
            params = {k: (list(w.value) if isinstance(w.value, tuple) else w.value) for k, w in c["params"].items()}
            cfg[stage] = {"on": c["on"].value, "method": c["method"].value, "params": params}
        return cfg

    def update(_=None):
        if state.get("busy"):
            return
        rec = get_record(slice_dd.value)
        cfg = current_cfg()
        result, seconds = M.timed(render, rec, cfg, state["cache"])
        title = f"slice {rec['id']} ({data.LABEL_NAMES[rec['label']]}): {describe_cfg(cfg)}"
        state["fig"] = build_figure(result, title, gt_cb.value, pred_cb.value)
        with out:
            out.clear_output(wait=True)
            display(state["fig"])
        table.value = metrics_table_html(result["metrics"])
        status.value = f"<span style='color:#52514e'>updated in {seconds:.2f} s</span>"

    def on_method_change(stage):
        def handler(change):
            state["busy"] = True
            controls[stage]["params"] = make_param_widgets(stage, change["new"])
            controls[stage]["box"].children = tuple(controls[stage]["params"].values())
            state["busy"] = False
            update()
        return handler

    def on_save(_):
        if state["fig"] is None:
            return
        cfg = current_cfg()
        tag = "_".join(cfg[s]["method"] for s in pipeline.STAGES if cfg[s]["on"]) or "original"
        path = save_view(state["fig"], results_dir, f"panel_slice{slice_dd.value}_{tag}.png")
        status.value = f"<span style='color:#52514e'>saved {path.name} in results/</span>"

    columns = []
    for stage in pipeline.STAGES:
        mod = MODULES[stage]
        method = start[stage]["method"]
        on = W.Checkbox(value=bool(start[stage].get("on", True)), description=MODULE_TITLES[stage], indent=False)
        method_dd = W.Dropdown(options=list(mod.METHODS), value=method, description="method",
                               style={"description_width": "105px"}, layout=W.Layout(width="300px"))
        controls[stage] = {"on": on, "method": method_dd, "params": {}, "box": W.VBox()}
        controls[stage]["params"] = make_param_widgets(stage, method, start[stage].get("params"))
        controls[stage]["box"].children = tuple(controls[stage]["params"].values())
        on.observe(update, names="value")
        method_dd.observe(on_method_change(stage), names="value")
        columns.append(W.VBox([on, method_dd, controls[stage]["box"]], layout=W.Layout(margin="0 18px 0 0")))

    for w in (slice_dd, gt_cb, pred_cb):
        w.observe(update, names="value")
    save_btn.on_click(on_save)

    panel = W.VBox([
        W.HBox([slice_dd, gt_cb, pred_cb, save_btn, status], layout=W.Layout(align_items="center", gap="14px")),
        W.HBox(columns),
        out,
        table,
    ])
    display(panel)
    update()
    return panel
