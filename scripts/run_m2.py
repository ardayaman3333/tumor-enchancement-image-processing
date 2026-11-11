"""Module 2 experiments: tuning on val, evaluation on test, figures (SPEC section 7).

Usage: python -m scripts.run_m2 [tune] [evaluate] [figures]     (no argument = all three)

Outputs in results/:
    m2_val_grid.csv, best_params_m2.json
    m2_test_per_slice.csv, m2_test_metrics.csv, m2_wilcoxon.csv, m2_runtime.csv
    (roi_dice_otsu: Dice of a plain Otsu threshold inside the GT box + 20 px, a secondary,
    segmentation-based view of the same methods, comparable to Saifullah et al. 2024)
    m2_grid.png, m2_histograms.png, m2_failures.png, m2_bars.png
"""
from __future__ import annotations

import sys
from functools import partial

import numpy as np
import pandas as pd
from skimage.filters import threshold_otsu

from scripts import common as C
from src import data, m2_contrast as m2, metrics as M

BASELINE = "original"
METRICS = ["cnr", "tumor_contrast", "boundary_sharpness", "ssim_vs_original", "ring_std", "ring_std_raw",
           "roi_dice_otsu"]
COLORS = {BASELINE: C.BASELINE_COLOR, **{m: C.PALETTE[k] for k, m in enumerate(m2.METHODS)}}


# --------------------------------------------------------------------------- tuning (val)
def _tune_slice(slice_id: str) -> list[dict]:
    rec = data.load_dataset(ids=[slice_id])[0]
    img, mask = rec["image"], rec["mask"]
    rows = [{"id": slice_id, "method": BASELINE, "params": "{}",
             "cnr": M.cnr(img, mask), "tumor_contrast": M.tumor_contrast(img, mask)}]
    for method in m2.METHODS:
        for params in C.grid_combos(m2.PARAM_GRIDS[method]):
            out = m2.enhance(img, method, **params)
            rows.append({"id": slice_id, "method": method, "params": C.params_key(params),
                         "cnr": M.cnr(out, mask, original=img),
                         "tumor_contrast": M.tumor_contrast(out, mask, original=img)})
    return rows


def tune(n_slices: int | None = None, workers: int | None = None) -> dict:
    """Grid search on the val split. Selection: mean CNR (tumor versus ring)."""
    ids = data.subset_ids(data.load_split()["val"], n_slices)
    print(f"[m2] tuning on {len(ids)} val slices", flush=True)
    df = pd.DataFrame(C.flatten(C.parallel_map(_tune_slice, ids, workers, "m2 tune")))
    grid = df.groupby(["method", "params"], sort=False)[["cnr", "tumor_contrast"]].mean()
    grid.columns = ["cnr_mean", "tumor_contrast_mean"]
    grid = grid.reset_index()
    grid["n_slices"] = len(ids)
    grid = grid.sort_values(["method", "cnr_mean"], ascending=[True, False])
    grid.to_csv(C.RESULTS / "m2_val_grid.csv", index=False)

    base_cnr = float(grid[grid["method"] == BASELINE]["cnr_mean"].iloc[0])
    best = {"selection_metric": "mean CNR (tumor versus ring) on the val split", "n_val_slices": len(ids),
            "baseline_val_cnr": base_cnr, "methods": {}}
    for method in m2.METHODS:
        row = grid[grid["method"] == method].iloc[0]
        best["methods"][method] = {"params": C.load_json_str(row["params"]), "val_cnr": float(row["cnr_mean"]),
                                   "val_tumor_contrast": float(row["tumor_contrast_mean"])}
    best["best_method"] = max(best["methods"], key=lambda m: best["methods"][m]["val_cnr"])
    best["best_params"] = best["methods"][best["best_method"]]["params"]
    C.save_json(best, C.RESULTS / "best_params_m2.json")
    print(f"[m2] best method on val: {best['best_method']} {best['best_params']} "
          f"(val CNR {best['methods'][best['best_method']]['val_cnr']:.3f}, unprocessed {base_cnr:.3f})", flush=True)
    return best


# --------------------------------------------------------------------------- evaluation (test)
def otsu_seg(x):
    """Plain Otsu threshold (bright = foreground), used for the segmentation-based comparison."""
    if float(x.max()) <= float(x.min()):
        return np.zeros(x.shape, dtype=bool)
    return x > threshold_otsu(x)


def _metrics_row(out, img, mask) -> dict:
    ring = M.ring_mask(mask, img)
    return {"roi_dice_otsu": M.roi_dice(out, mask, otsu_seg),
            "cnr": M.cnr(out, mask, original=img),
            "tumor_contrast": M.tumor_contrast(out, mask, original=img),
            "boundary_sharpness": M.boundary_sharpness(out, mask),
            "ssim_vs_original": M.ssim(img, out),
            "ring_std": M.ring_std(out, mask, original=img),
            "ring_std_raw": float(out[ring].std()) if ring.any() else np.nan}


def _eval_slice(slice_id: str, best: dict) -> list[dict]:
    rec = data.load_dataset(ids=[slice_id])[0]
    img, mask = rec["image"], rec["mask"]
    rows = [{"id": slice_id, "label": rec["label"], "method": BASELINE, **_metrics_row(img, img, mask)}]
    for method in m2.METHODS:
        out = m2.enhance(img, method, **best["methods"][method]["params"])
        rows.append({"id": slice_id, "label": rec["label"], "method": method, **_metrics_row(out, img, mask)})
    return rows


def measure_runtime(best: dict, ids: list[str]) -> pd.DataFrame:
    images = [r["image"] for r in data.load_dataset(ids=ids)]
    rows = []
    for method in m2.METHODS:
        params = best["methods"][method]["params"]
        m2.enhance(images[0], method, **params)  # warm-up
        times = [M.timed(m2.enhance, x, method, **params)[1] for x in images]
        rows.append({"method": method, "runtime_s_mean": float(np.mean(times)),
                     "runtime_s_std": float(np.std(times)), "n": len(times)})
    return pd.DataFrame(rows)


def evaluate(workers: int | None = None) -> pd.DataFrame:
    best = C.load_json(C.RESULTS / "best_params_m2.json")
    ids = data.load_split()["test"]
    print(f"[m2] evaluating on {len(ids)} test slices", flush=True)
    df = pd.DataFrame(C.flatten(C.parallel_map(partial(_eval_slice, best=best), ids, workers, "m2 test")))
    df.to_csv(C.RESULTS / "m2_test_per_slice.csv", index=False)
    summary = C.summarize(df, ["method"], METRICS)
    runtime = measure_runtime(best, ids)
    runtime.to_csv(C.RESULTS / "m2_runtime.csv", index=False)
    summary = summary.merge(runtime[["method", "runtime_s_mean"]], on="method", how="left")
    summary.to_csv(C.RESULTS / "m2_test_metrics.csv", index=False)
    C.wilcoxon_vs_baseline(df, METRICS, BASELINE, ["id"]).to_csv(C.RESULTS / "m2_wilcoxon.csv", index=False)
    print(summary[summary["group"] == "overall"].round(4).to_string(index=False), flush=True)
    return summary


# --------------------------------------------------------------------------- figures
def fig_grid(best: dict):
    import matplotlib.pyplot as plt
    examples = C.example_ids()
    recs = C.records_by_id(examples.values())
    cols = [BASELINE] + list(m2.METHODS)
    fig, axes = plt.subplots(3, len(cols), figsize=(2.05 * len(cols), 7.9))
    for r, (name, sid) in enumerate(examples.items()):
        rec = recs[sid]
        for c, col in enumerate(cols):
            out = rec["image"] if col == BASELINE else m2.enhance(rec["image"], col, **best["methods"][col]["params"])
            C.show(axes[r, c], out, f"{col}\nCNR {M.cnr(out, rec['mask'], original=rec['image']):.2f}")
            C.contour(axes[r, c], rec["mask"], lw=0.6)
        axes[r, 0].set_ylabel(f"{name}\n(slice {sid})", fontsize=9)
    fig.suptitle("Module 2: original and every contrast method with tuned parameters (GT contour in cyan)",
                 fontsize=10)
    fig.tight_layout(h_pad=1.6)
    return C.save_fig(fig, "m2_grid.png")


def fig_histograms(best: dict):
    import matplotlib.pyplot as plt
    sid = C.example_ids()["meningioma"]
    rec = C.records_by_id([sid])[sid]
    img = rec["image"]
    head = img > 0
    bins = np.linspace(0, 1, 65)
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True, sharey=True)
    for ax, method in zip(axes.ravel(), m2.METHODS):
        out = m2.enhance(img, method, **best["methods"][method]["params"])
        ax.hist(img[head], bins=bins, color=C.BASELINE_COLOR, alpha=0.55, label="original", density=True)
        ax.hist(out[head], bins=bins, histtype="step", color=COLORS[method], linewidth=1.6, label=method,
                density=True)
        ax.set_title(f"{method} {best['methods'][method]['params'] or ''}", fontsize=9)
        ax.legend(loc="upper right", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("intensity")
    for ax in axes[:, 0]:
        ax.set_ylabel("density")
    fig.suptitle(f"Module 2: intensity histograms before and after (slice {sid}, pixels inside the head)",
                 fontsize=10)
    fig.tight_layout()
    return C.save_fig(fig, "m2_histograms.png")


def failure_table(best: dict) -> pd.DataFrame:
    df = pd.read_csv(C.RESULTS / "m2_test_per_slice.csv", dtype={"id": str})
    wide = df.pivot(index="id", columns="method", values="cnr")
    gain = (wide[best["best_method"]] - wide[BASELINE]).rename("cnr_gain").dropna().sort_values(ascending=False)
    out = gain.reset_index().merge(df[df["method"] == BASELINE][["id", "label", "cnr"]], on="id")
    out = out.rename(columns={"cnr": "cnr_original"})
    out["cnr_processed"] = out["cnr_original"] + out["cnr_gain"]
    out["tumor_type"] = out["label"].map(data.LABEL_NAMES)
    return out


def gain_summary() -> pd.DataFrame:
    """CNR change per method, split by tumor polarity (results/m2_gain_summary.csv).

    'bright' = test slices whose tumor is brighter than its ring in the original image
    (results/dataset_stats_per_slice.csv), 'dark' = the others. For each method: share of slices
    whose CNR improves over the unprocessed image and the mean CNR change, overall and per group.
    """
    df = pd.read_csv(C.RESULTS / "m2_test_per_slice.csv", dtype={"id": str})
    wide = df.pivot(index="id", columns="method", values="cnr")
    stats = pd.read_csv(C.RESULTS / "dataset_stats_per_slice.csv", dtype={"id": str}).set_index("id")
    bright = stats["tumor_brighter_than_ring"].reindex(wide.index).astype(bool)
    rows = []
    for method in m2.METHODS:
        gain = wide[method] - wide[BASELINE]
        rows.append({"method": method, "n_bright": int(bright.sum()), "n_dark": int((~bright).sum()),
                     "share_cnr_improved": float((gain > 0).mean()), "mean_cnr_gain": float(gain.mean()),
                     "share_cnr_improved_bright": float((gain[bright] > 0).mean()),
                     "mean_cnr_gain_bright": float(gain[bright].mean()),
                     "share_cnr_improved_dark": float((gain[~bright] > 0).mean()),
                     "mean_cnr_gain_dark": float(gain[~bright].mean())})
    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS / "m2_gain_summary.csv", index=False)
    return out


def fig_failures(best: dict):
    import matplotlib.pyplot as plt
    method = best["best_method"]
    table = failure_table(best)
    picks = pd.concat([table.head(3).assign(case="best"), table.tail(3).iloc[::-1].assign(case="worst")])
    picks.to_csv(C.RESULTS / "m2_failure_cases.csv", index=False)
    recs = C.records_by_id(picks["id"])
    fig, axes = plt.subplots(len(picks), 4, figsize=(9.6, 2.45 * len(picks)))
    for r, row in enumerate(picks.itertuples()):
        rec = recs[row.id]
        img, mask = rec["image"], rec["mask"]
        out = m2.enhance(img, method, **best["methods"][method]["params"])
        r0, r1, c0, c1 = C.crop_box(mask)
        C.show(axes[r, 0], img, "original, full slice" if r == 0 else None)
        C.contour(axes[r, 0], mask, lw=0.8)
        C.show(axes[r, 1], out, f"{method}, full slice" if r == 0 else None)
        C.contour(axes[r, 1], mask, lw=0.8)
        C.show(axes[r, 2], img[r0:r1, c0:c1], "original (tumor crop)" if r == 0 else None)
        C.contour(axes[r, 2], mask[r0:r1, c0:c1], lw=0.7)
        C.show(axes[r, 3], out[r0:r1, c0:c1], f"{method} (tumor crop)" if r == 0 else None)
        C.contour(axes[r, 3], mask[r0:r1, c0:c1], lw=0.7)
        axes[r, 0].set_ylabel(f"{row.case} #{r % 3 + 1}: slice {row.id}\n{row.tumor_type}\n"
                              f"CNR {row.cnr_original:.2f} -> {row.cnr_original + row.cnr_gain:.2f}", fontsize=8)
    fig.suptitle(f"Module 2 failure analysis: largest and smallest CNR change of {method} versus the original",
                 fontsize=10)
    fig.tight_layout()
    return C.save_fig(fig, "m2_failures.png")


def fig_bars():
    import matplotlib.pyplot as plt
    df = pd.read_csv(C.RESULTS / "m2_test_metrics.csv")
    methods = [BASELINE] + list(m2.METHODS)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.9]})
    sub = df[df["group"] == "overall"].set_index("method").loc[methods]
    ci = 1.96 * sub["cnr_std"] / np.sqrt(sub["n"])
    bars = axes[0].bar(methods, sub["cnr_mean"], 0.55, color=[COLORS[m] for m in methods], yerr=ci,
                       error_kw={"elinewidth": 0.9, "ecolor": C.INK_2, "capsize": 2})
    axes[0].bar_label(bars, fmt="%.2f", fontsize=8, color=C.INK_2, padding=3)
    axes[0].set_ylabel("mean CNR")
    axes[0].set_title("CNR on the test split, all tumor types")
    axes[0].tick_params(axis="x", length=0, labelrotation=20)
    types = list(data.LABEL_NAMES.values())
    series, errors = {}, {}
    for m in methods:
        rows = df[df["method"] == m].set_index("group").loc[types]
        series[m] = rows["cnr_mean"].tolist()
        errors[m] = (1.96 * rows["cnr_std"] / np.sqrt(rows["n"])).tolist()
    C.grouped_bars(axes[1], types, series, errors=errors, colors=COLORS, ylabel="mean CNR")
    axes[1].set_title("CNR per tumor type")
    axes[1].legend(ncol=4, fontsize=8, loc="upper right")
    fig.suptitle("Module 2: mean CNR per method (error bars: 95% confidence interval of the mean)", fontsize=10)
    fig.tight_layout()
    return C.save_fig(fig, "m2_bars.png")


def make_figures():
    C.setup_style()
    best = C.load_json(C.RESULTS / "best_params_m2.json")
    gain_summary()
    return [fig_grid(best), fig_histograms(best), fig_failures(best), fig_bars()]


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
