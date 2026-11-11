"""Module 3 experiments: tuning on val, evaluation on test, figures (SPEC section 7).

Usage: python -m scripts.run_m3 [tune] [evaluate] [figures]     (no argument = all three)

Every variant is "enhancement + threshold + clean_mask". The segmentation is evaluated inside the
ROI box (GT bounding box + 20 px, largest connected component kept): a semi-supervised evaluation
that isolates the effect of the enhancement from the problem of finding the tumor.

Variants
    none+otsu        baseline: Otsu on the unprocessed image
    none+adaptive    adaptive (local) threshold on the unprocessed image
    tophat, multiscale_tophat, gradient    morphological enhancement, then Otsu

Outputs in results/:
    m3_val_grid.csv, best_params_m3.json
    m3_test_per_slice.csv, m3_test_metrics.csv, m3_wilcoxon.csv, m3_runtime.csv
    m3_grid.png, m3_failures.png, m3_bars.png
"""
from __future__ import annotations

import sys
from functools import partial

import numpy as np
import pandas as pd

from scripts import common as C
from src import data, m3_morph as m3, metrics as M

BASELINE = "none+otsu"
ADAPTIVE = "none+adaptive"
VARIANTS = [BASELINE, ADAPTIVE] + list(m3.METHODS)
METRICS = ["roi_dice", "roi_iou", "whole_slice_dice", "cnr", "boundary_sharpness"]
COLORS = {BASELINE: C.BASELINE_COLOR, ADAPTIVE: C.PALETTE[3],
          **{m: C.PALETTE[k] for k, m in enumerate(m3.METHODS)}}


def seg_otsu(x):
    return m3.clean_mask(m3.segment(x, "otsu"))


def make_seg_adaptive(params: dict):
    def seg(x):
        return m3.clean_mask(m3.segment(x, "adaptive", **params))
    return seg


def apply_variant(img, variant: str, params: dict):
    """Return (enhanced image, segmentation function) for a variant."""
    if variant == BASELINE:
        return img, seg_otsu
    if variant == ADAPTIVE:
        return img, make_seg_adaptive(params)
    return m3.enhance(img, variant, **params), seg_otsu


# --------------------------------------------------------------------------- tuning (val)
def _variant_grid(variant: str) -> list[dict]:
    if variant == BASELINE:
        return [{}]
    return C.grid_combos(m3.PARAM_GRIDS["adaptive" if variant == ADAPTIVE else variant])


def _tune_slice(slice_id: str) -> list[dict]:
    rec = data.load_dataset(ids=[slice_id])[0]
    img, mask = rec["image"], rec["mask"]
    rows = []
    for variant in VARIANTS:
        for params in _variant_grid(variant):
            out, seg = apply_variant(img, variant, params)
            rows.append({"id": slice_id, "method": variant, "params": C.params_key(params),
                         "roi_dice": M.roi_dice(out, mask, seg)})
    return rows


def tune(n_slices: int | None = None, workers: int | None = None) -> dict:
    """Grid search on the val split. Selection: mean roi_dice."""
    ids = data.subset_ids(data.load_split()["val"], n_slices)
    print(f"[m3] tuning on {len(ids)} val slices", flush=True)
    df = pd.DataFrame(C.flatten(C.parallel_map(_tune_slice, ids, workers, "m3 tune")))
    grid = df.groupby(["method", "params"], sort=False)["roi_dice"].agg(["mean", "std"]).reset_index()
    grid.columns = ["method", "params", "roi_dice_mean", "roi_dice_std"]
    grid["n_slices"] = len(ids)
    grid = grid.sort_values(["method", "roi_dice_mean"], ascending=[True, False])
    grid.to_csv(C.RESULTS / "m3_val_grid.csv", index=False)

    best = {"selection_metric": "mean roi_dice (Otsu inside the GT box + 20 px) on the val split",
            "n_val_slices": len(ids), "methods": {}}
    for variant in VARIANTS:
        row = grid[grid["method"] == variant].iloc[0]
        best["methods"][variant] = {"params": C.load_json_str(row["params"]),
                                    "val_roi_dice": float(row["roi_dice_mean"])}
    best["baseline_val_roi_dice"] = best["methods"][BASELINE]["val_roi_dice"]
    best["best_method"] = max(m3.METHODS, key=lambda m: best["methods"][m]["val_roi_dice"])
    best["best_params"] = best["methods"][best["best_method"]]["params"]
    best["segmentation"] = {"method": "otsu", "params": {}}
    best["adaptive_params"] = best["methods"][ADAPTIVE]["params"]
    C.save_json(best, C.RESULTS / "best_params_m3.json")
    print(f"[m3] best enhancement on val: {best['best_method']} {best['best_params']} "
          f"(val roi_dice {best['methods'][best['best_method']]['val_roi_dice']:.3f}, "
          f"baseline {best['baseline_val_roi_dice']:.3f})", flush=True)
    return best


# --------------------------------------------------------------------------- evaluation (test)
def _eval_slice(slice_id: str, best: dict) -> list[dict]:
    rec = data.load_dataset(ids=[slice_id])[0]
    img, mask = rec["image"], rec["mask"]
    rows = []
    for variant in VARIANTS:
        out, seg = apply_variant(img, variant, best["methods"][variant]["params"])
        pred = M.roi_segment(out, mask, seg)
        rows.append({"id": slice_id, "label": rec["label"], "method": variant,
                     "roi_dice": M.dice(pred, mask), "roi_iou": M.iou(pred, mask),
                     "whole_slice_dice": M.whole_slice_dice(out, mask, seg),
                     "cnr": M.cnr(out, mask, original=img),
                     "boundary_sharpness": M.boundary_sharpness(out, mask)})
    return rows


def measure_runtime(best: dict, ids: list[str]) -> pd.DataFrame:
    """Seconds per slice: enhancement of the full slice plus the ROI segmentation."""
    recs = data.load_dataset(ids=ids)
    rows = []
    for variant in VARIANTS:
        params = best["methods"][variant]["params"]

        def run(rec):
            out, seg = apply_variant(rec["image"], variant, params)
            return M.roi_segment(out, rec["mask"], seg)

        run(recs[0])  # warm-up
        times = [M.timed(run, r)[1] for r in recs]
        rows.append({"method": variant, "runtime_s_mean": float(np.mean(times)),
                     "runtime_s_std": float(np.std(times)), "n": len(times)})
    return pd.DataFrame(rows)


def evaluate(workers: int | None = None) -> pd.DataFrame:
    best = C.load_json(C.RESULTS / "best_params_m3.json")
    ids = data.load_split()["test"]
    print(f"[m3] evaluating on {len(ids)} test slices", flush=True)
    df = pd.DataFrame(C.flatten(C.parallel_map(partial(_eval_slice, best=best), ids, workers, "m3 test")))
    df.to_csv(C.RESULTS / "m3_test_per_slice.csv", index=False)
    summary = C.summarize(df, ["method"], METRICS)
    runtime = measure_runtime(best, ids)
    runtime.to_csv(C.RESULTS / "m3_runtime.csv", index=False)
    summary = summary.merge(runtime[["method", "runtime_s_mean"]], on="method", how="left")
    summary.to_csv(C.RESULTS / "m3_test_metrics.csv", index=False)
    C.wilcoxon_vs_baseline(df, METRICS, BASELINE, ["id"]).to_csv(C.RESULTS / "m3_wilcoxon.csv", index=False)
    print(summary[summary["group"] == "overall"].round(4).to_string(index=False), flush=True)
    return summary


# --------------------------------------------------------------------------- figures
def fig_grid(best: dict):
    import matplotlib.pyplot as plt
    method = best["best_method"]
    examples = C.example_ids()
    recs = C.records_by_id(examples.values())
    titles = ["original + GT", f"enhanced ({method})", "Otsu in ROI, original", f"Otsu in ROI, {method}",
              "Otsu on whole slice (largest component)"]
    fig, axes = plt.subplots(3, 5, figsize=(12.5, 7.6))
    for r, (name, sid) in enumerate(examples.items()):
        rec = recs[sid]
        img, mask = rec["image"], rec["mask"]
        enh = m3.enhance(img, method, **best["methods"][method]["params"])
        r0, r1, c0, c1 = C.crop_box(mask)
        crop = (slice(r0, r1), slice(c0, c1))
        pred_base = M.roi_segment(img, mask, seg_otsu)
        pred_enh = M.roi_segment(enh, mask, seg_otsu)
        pred_whole = M.whole_slice_segment(enh, seg_otsu)
        cells = [(img[crop], None, None),
                 (enh[crop], None, None),
                 (img[crop], pred_base[crop], f"Dice {M.dice(pred_base, mask):.2f}"),
                 (enh[crop], pred_enh[crop], f"Dice {M.dice(pred_enh, mask):.2f}"),
                 (enh, pred_whole, f"Dice {M.dice(pred_whole, mask):.2f}")]
        for c, (im, pred, note) in enumerate(cells):
            title = titles[c] if r == 0 else ""
            C.show(axes[r, c], im, (title + ("\n" if title and note else "") + (note or "")) or None)
            C.contour(axes[r, c], mask if c == 4 else mask[crop], lw=0.9)
            if pred is not None:
                C.contour(axes[r, c], pred, color=C.PRED_COLOR, lw=0.9)
        axes[r, 0].set_ylabel(f"{name}\n(slice {sid})", fontsize=9)
    fig.suptitle("Module 3: enhancement and thresholding (GT contour cyan, predicted mask contour orange)",
                 fontsize=10)
    fig.tight_layout()
    return C.save_fig(fig, "m3_grid.png")


def failure_table(best: dict) -> pd.DataFrame:
    df = pd.read_csv(C.RESULTS / "m3_test_per_slice.csv", dtype={"id": str})
    wide = df.pivot(index="id", columns="method", values="roi_dice")
    gain = (wide[best["best_method"]] - wide[BASELINE]).rename("roi_dice_gain").sort_values(ascending=False)
    out = gain.reset_index().merge(df[df["method"] == BASELINE][["id", "label", "roi_dice"]], on="id")
    out = out.rename(columns={"roi_dice": "roi_dice_baseline"})
    out["roi_dice_enhanced"] = out["roi_dice_baseline"] + out["roi_dice_gain"]
    out["tumor_type"] = out["label"].map(data.LABEL_NAMES)
    return out


def gain_summary() -> pd.DataFrame:
    """ROI Dice per variant split by tumor polarity (results/m3_gain_summary.csv).

    'bright' = test slices whose tumor is brighter than its ring in the original image, 'dark' =
    the others. Also: share of slices with a usable (>= 0.7) and a failed (< 0.1) ROI Dice, and
    the share of slices that get better or worse than the baseline by more than 0.01.
    """
    df = pd.read_csv(C.RESULTS / "m3_test_per_slice.csv", dtype={"id": str})
    wide = df.pivot(index="id", columns="method", values="roi_dice")
    stats = pd.read_csv(C.RESULTS / "dataset_stats_per_slice.csv", dtype={"id": str}).set_index("id")
    bright = stats["tumor_brighter_than_ring"].reindex(wide.index).astype(bool)
    rows = []
    for variant in VARIANTS:
        gain = wide[variant] - wide[BASELINE]
        rows.append({"method": variant, "n_bright": int(bright.sum()), "n_dark": int((~bright).sum()),
                     "roi_dice_bright": float(wide.loc[bright, variant].mean()),
                     "roi_dice_dark": float(wide.loc[~bright, variant].mean()),
                     "share_dice_ge_0.7": float((wide[variant] >= 0.7).mean()),
                     "share_dice_lt_0.1": float((wide[variant] < 0.1).mean()),
                     "share_better_than_baseline": float((gain > 0.01).mean()),
                     "share_worse_than_baseline": float((gain < -0.01).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS / "m3_gain_summary.csv", index=False)
    return out


def fig_failures(best: dict):
    import matplotlib.pyplot as plt
    method = best["best_method"]
    table = failure_table(best)
    picks = pd.concat([table.head(3).assign(case="best"), table.tail(3).iloc[::-1].assign(case="worst")])
    picks.to_csv(C.RESULTS / "m3_failure_cases.csv", index=False)
    recs = C.records_by_id(picks["id"])
    fig, axes = plt.subplots(len(picks), 4, figsize=(9.6, 2.45 * len(picks)))
    for r, row in enumerate(picks.itertuples()):
        rec = recs[row.id]
        img, mask = rec["image"], rec["mask"]
        enh = m3.enhance(img, method, **best["methods"][method]["params"])
        r0, r1, c0, c1 = C.crop_box(mask)
        crop = (slice(r0, r1), slice(c0, c1))
        pred_base = M.roi_segment(img, mask, seg_otsu)
        pred_enh = M.roi_segment(enh, mask, seg_otsu)
        C.show(axes[r, 0], img, "original, full slice" if r == 0 else None)
        C.contour(axes[r, 0], mask, lw=0.8)
        C.show(axes[r, 1], img[crop], ("Otsu in ROI, original\n" if r == 0 else "") +
               f"Dice {row.roi_dice_baseline:.2f}")
        C.contour(axes[r, 1], mask[crop], lw=0.9)
        C.contour(axes[r, 1], pred_base[crop], color=C.PRED_COLOR, lw=0.9)
        C.show(axes[r, 2], enh[crop], f"enhanced ({method})" if r == 0 else None)
        C.contour(axes[r, 2], mask[crop], lw=0.9)
        C.show(axes[r, 3], enh[crop], (f"Otsu in ROI, {method}\n" if r == 0 else "") +
               f"Dice {row.roi_dice_baseline + row.roi_dice_gain:.2f}")
        C.contour(axes[r, 3], mask[crop], lw=0.9)
        C.contour(axes[r, 3], pred_enh[crop], color=C.PRED_COLOR, lw=0.9)
        axes[r, 0].set_ylabel(f"{row.case} #{r % 3 + 1}: slice {row.id}\n{row.tumor_type}, "
                              f"{row.roi_dice_gain:+.2f} Dice", fontsize=8)
    fig.suptitle(f"Module 3 failure analysis: largest roi_dice gain and loss of {method} versus Otsu on the "
                 "original (GT cyan, prediction orange)", fontsize=10)
    fig.tight_layout()
    return C.save_fig(fig, "m3_failures.png")


def fig_bars():
    import matplotlib.pyplot as plt
    df = pd.read_csv(C.RESULTS / "m3_test_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.9, 1]})
    types = list(C.GROUPS)
    series, errors = {}, {}
    for m in VARIANTS:
        rows = df[df["method"] == m].set_index("group").loc[types]
        series[m] = rows["roi_dice_mean"].tolist()
        errors[m] = (1.96 * rows["roi_dice_std"] / np.sqrt(rows["n"])).tolist()
    C.grouped_bars(axes[0], types, series, errors=errors, colors=COLORS, ylabel="mean roi_dice", fmt="%.2f")
    axes[0].set_title("ROI Dice (threshold inside the GT box + 20 px)")
    axes[0].set_ylim(0, 1)
    axes[0].legend(ncol=5, fontsize=8, loc="upper center")
    sub = df[df["group"] == "overall"].set_index("method").loc[VARIANTS]
    bars = axes[1].bar(VARIANTS, sub["whole_slice_dice_mean"], 0.55, color=[COLORS[m] for m in VARIANTS])
    axes[1].bar_label(bars, fmt="%.3f", fontsize=8, color=C.INK_2, padding=3)
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("mean whole_slice_dice")
    axes[1].set_title("Whole-slice Dice (no GT box), all types")
    axes[1].tick_params(axis="x", length=0, labelrotation=25)
    fig.suptitle("Module 3: segmentation quality per method on the test split "
                 "(error bars: 95% confidence interval of the mean)", fontsize=10)
    fig.tight_layout()
    return C.save_fig(fig, "m3_bars.png")


def make_figures():
    C.setup_style()
    best = C.load_json(C.RESULTS / "best_params_m3.json")
    gain_summary()
    return [fig_grid(best), fig_failures(best), fig_bars()]


def main(argv=None):
    steps = (argv if argv is not None else sys.argv[1:]) or ["tune", "evaluate", "figures"]
    if "tune" in steps:
        tune()
    if "evaluate" in steps:
        evaluate()
    if "figures" in steps:
        for p in make_figures():
            print("wrote", p)


if __name__ == "__main__":
    main()
