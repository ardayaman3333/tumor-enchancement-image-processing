"""Full pipeline ablation on the test split (SPEC section 7, item 5).

Usage: python -m scripts.run_pipeline [evaluate] [figures]     (no argument = both)

Four configurations (each adds one stage with its tuned parameters):
    raw, +M1, +M1+M2, +M1+M2+M3
evaluated on the clean test slices and, as a stress test, on the same slices with Gaussian
noise (sigma = 10) added to the input.

Outputs in results/:
    pipeline_test_per_slice.csv, pipeline_test_metrics.csv, pipeline_wilcoxon.csv, pipeline_runtime.csv
    pipeline_ablation.png, pipeline_stages.png, pipeline_failures.png
"""
from __future__ import annotations

import sys
from functools import partial

import numpy as np
import pandas as pd

from scripts import common as C
from src import data, metrics as M, pipeline

CONFIGS = ["raw", "+M1", "+M1+M2", "+M1+M2+M3"]
STAGE_KEY = {"raw": None, "+M1": "denoised", "+M1+M2": "contrast", "+M1+M2+M3": "morph"}
FLAGS = {"raw": (False, False, False), "+M1": (True, False, False), "+M1+M2": (True, True, False),
         "+M1+M2+M3": (True, True, True)}
INPUTS = ["clean", "noisy"]
STRESS = ("gaussian", 10)
METRICS = ["roi_dice", "whole_slice_dice", "cnr", "boundary_sharpness"]
COLORS = {"clean": C.PALETTE[0], "noisy": C.PALETTE[1]}


def stage_images(x, cfg) -> dict:
    """Final image of every configuration, from a single run of the full pipeline."""
    out = pipeline.run(x, cfg)
    return {name: (x if key is None else out[key]) for name, key in STAGE_KEY.items()}


def input_image(rec, which: str):
    if which == "clean":
        return rec["image"]
    kind, sigma = STRESS
    return data.add_noise(rec["image"], sigma, kind, rng=data.noise_rng(rec["id"], sigma, kind))


def _eval_slice(slice_id: str, cfg: dict) -> list[dict]:
    rec = data.load_dataset(ids=[slice_id])[0]
    mask = rec["mask"]
    seg = pipeline.seg_fn(cfg)
    rows = []
    for which in INPUTS:
        images = stage_images(input_image(rec, which), cfg)
        for name, img in images.items():
            rows.append({"id": slice_id, "label": rec["label"], "input": which, "config": name,
                         "roi_dice": M.roi_dice(img, mask, seg),
                         "whole_slice_dice": M.whole_slice_dice(img, mask, seg),
                         "cnr": M.cnr(img, mask, original=rec["image"]),
                         "boundary_sharpness": M.boundary_sharpness(img, mask)})
    return rows


def measure_runtime(cfg: dict, ids: list[str]) -> pd.DataFrame:
    """Seconds per slice of pipeline.run for every configuration (clean input, sequential)."""
    images = [r["image"] for r in data.load_dataset(ids=ids)]
    rows = []
    for name in CONFIGS:
        sub = pipeline.make_cfg(cfg, *FLAGS[name])
        pipeline.run(images[0], sub)  # warm-up
        times = [M.timed(pipeline.run, x, sub)[1] for x in images]
        rows.append({"config": name, "runtime_s_mean": float(np.mean(times)),
                     "runtime_s_std": float(np.std(times)), "n": len(times)})
    return pd.DataFrame(rows)


def evaluate(workers: int | None = None) -> pd.DataFrame:
    cfg = pipeline.load_best_params(C.RESULTS)
    C.save_json(cfg, C.RESULTS / "pipeline_config.json")
    ids = data.load_split()["test"]
    print(f"[pipeline] evaluating on {len(ids)} test slices with {cfg}", flush=True)
    df = pd.DataFrame(C.flatten(C.parallel_map(partial(_eval_slice, cfg=cfg), ids, workers, "pipeline test")))
    df.to_csv(C.RESULTS / "pipeline_test_per_slice.csv", index=False)
    summary = C.summarize(df, ["input", "config"], METRICS)
    runtime = measure_runtime(cfg, ids)
    runtime.to_csv(C.RESULTS / "pipeline_runtime.csv", index=False)
    summary = summary.merge(runtime[["config", "runtime_s_mean"]], on="config", how="left")
    summary.to_csv(C.RESULTS / "pipeline_test_metrics.csv", index=False)

    tests = []
    for which in INPUTS:
        sub = df[df["input"] == which]
        for prev, cur in zip(CONFIGS, CONFIGS[1:]):
            pair = sub[sub["config"].isin([prev, cur])]
            tests.append(C.wilcoxon_vs_baseline(pair, METRICS, prev, ["id"], method_col="config",
                                                extra={"input": which}))
        pair = sub[sub["config"].isin([CONFIGS[0], CONFIGS[-1]])]
        tests.append(C.wilcoxon_vs_baseline(pair, METRICS, CONFIGS[0], ["id"], method_col="config",
                                            extra={"input": which}))
    pd.concat(tests, ignore_index=True).drop_duplicates().to_csv(C.RESULTS / "pipeline_wilcoxon.csv", index=False)
    print(summary[summary["group"] == "overall"].round(4).to_string(index=False), flush=True)
    return summary


# --------------------------------------------------------------------------- figures
def fig_ablation():
    import matplotlib.pyplot as plt
    df = pd.read_csv(C.RESULTS / "pipeline_test_metrics.csv")
    df = df[df["group"] == "overall"]
    titles = {"roi_dice": "ROI Dice", "whole_slice_dice": "Whole-slice Dice", "cnr": "CNR",
              "boundary_sharpness": "Boundary sharpness"}
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
    for ax, metric in zip(axes, METRICS):
        series, errors = {}, {}
        for which in INPUTS:
            rows = df[df["input"] == which].set_index("config").loc[CONFIGS]
            label = "clean input" if which == "clean" else f"noisy input ({STRESS[0]}, sigma = {STRESS[1]})"
            series[label] = rows[f"{metric}_mean"].tolist()
            errors[label] = (1.96 * rows[f"{metric}_std"] / np.sqrt(rows["n"])).tolist()
        colors = dict(zip(series, (COLORS["clean"], COLORS["noisy"])))
        C.grouped_bars(ax, CONFIGS, series, errors=errors, colors=colors, fmt="%.2f")
        ax.set_title(titles[metric])
        ax.tick_params(axis="x", labelsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Pipeline ablation on the test split (mean, error bars: 95% confidence interval of the mean)",
                 fontsize=10)
    fig.tight_layout()
    return C.save_fig(fig, "pipeline_ablation.png")


def _stage_rows(fig_axes, rows_spec, recs, cfg):
    seg = pipeline.seg_fn(cfg)
    for r, (label, sid) in enumerate(rows_spec):
        rec = recs[sid]
        mask = rec["mask"]
        images = stage_images(rec["image"], cfg)
        r0, r1, c0, c1 = C.crop_box(mask)
        crop = (slice(r0, r1), slice(c0, c1))
        C.show(fig_axes[r, 0], rec["image"], "full slice + GT" if r == 0 else None)
        C.contour(fig_axes[r, 0], mask, lw=0.8)
        fig_axes[r, 0].set_ylabel(label, fontsize=8)
        for c, name in enumerate(CONFIGS, start=1):
            pred = M.roi_segment(images[name], mask, seg)
            C.show(fig_axes[r, c], images[name][crop], (f"{name}\n" if r == 0 else "") +
                   f"ROI Dice {M.dice(pred, mask):.2f}")
            C.contour(fig_axes[r, c], mask[crop], lw=0.9)
            C.contour(fig_axes[r, c], pred[crop], color=C.PRED_COLOR, lw=0.9)


def fig_stages():
    import matplotlib.pyplot as plt
    cfg = pipeline.load_best_params(C.RESULTS)
    examples = C.example_ids()
    recs = C.records_by_id(examples.values())
    fig, axes = plt.subplots(3, 5, figsize=(12.5, 7.7))
    _stage_rows(axes, [(f"{name}\n(slice {sid})", sid) for name, sid in examples.items()], recs, cfg)
    fig.suptitle("Every stage of the pipeline on one slice per tumor type "
                 "(GT cyan, Otsu-in-ROI prediction orange)", fontsize=10)
    fig.tight_layout()
    return C.save_fig(fig, "pipeline_stages.png")


def failure_table() -> pd.DataFrame:
    df = pd.read_csv(C.RESULTS / "pipeline_test_per_slice.csv", dtype={"id": str})
    df = df[df["input"] == "clean"]
    wide = df.pivot(index="id", columns="config", values="roi_dice")
    out = pd.DataFrame({"roi_dice_raw": wide[CONFIGS[0]], "roi_dice_full": wide[CONFIGS[-1]]})
    out["roi_dice_gain"] = out["roi_dice_full"] - out["roi_dice_raw"]
    out = out.sort_values("roi_dice_gain").reset_index()
    out = out.merge(df[df["config"] == CONFIGS[0]][["id", "label"]], on="id")
    out["tumor_type"] = out["label"].map(data.LABEL_NAMES)
    return out


def gain_summary() -> pd.DataFrame:
    """ROI Dice per configuration split by tumor polarity (results/pipeline_gain_summary.csv)."""
    df = pd.read_csv(C.RESULTS / "pipeline_test_per_slice.csv", dtype={"id": str})
    stats = pd.read_csv(C.RESULTS / "dataset_stats_per_slice.csv", dtype={"id": str}).set_index("id")
    rows = []
    for which in INPUTS:
        wide = df[df["input"] == which].pivot(index="id", columns="config", values="roi_dice")
        bright = stats["tumor_brighter_than_ring"].reindex(wide.index).astype(bool)
        for name in CONFIGS:
            rows.append({"input": which, "config": name,
                         "roi_dice_bright": float(wide.loc[bright, name].mean()),
                         "roi_dice_dark": float(wide.loc[~bright, name].mean()),
                         "share_dice_ge_0.7": float((wide[name] >= 0.7).mean()),
                         "share_dice_lt_0.1": float((wide[name] < 0.1).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS / "pipeline_gain_summary.csv", index=False)
    return out


def fig_failures():
    import matplotlib.pyplot as plt
    cfg = pipeline.load_best_params(C.RESULTS)
    picks = failure_table().head(3)
    picks.to_csv(C.RESULTS / "pipeline_failure_cases.csv", index=False)
    recs = C.records_by_id(picks["id"])
    fig, axes = plt.subplots(3, 5, figsize=(12.5, 7.7))
    rows = [(f"slice {r.id} ({r.tumor_type})\n{r.roi_dice_gain:+.2f} Dice vs raw", r.id) for r in picks.itertuples()]
    _stage_rows(axes, rows, recs, cfg)
    fig.suptitle("Pipeline failure cases: the three test slices with the largest ROI Dice loss of the full "
                 "pipeline versus the raw image", fontsize=10)
    fig.tight_layout()
    return C.save_fig(fig, "pipeline_failures.png")


def make_figures():
    C.setup_style()
    gain_summary()
    return [fig_ablation(), fig_stages(), fig_failures()]


def main(argv=None):
    steps = (argv if argv is not None else sys.argv[1:]) or ["evaluate", "figures"]
    if "evaluate" in steps:
        evaluate()
    if "figures" in steps:
        for p in make_figures():
            print("wrote", p)


if __name__ == "__main__":
    main()
