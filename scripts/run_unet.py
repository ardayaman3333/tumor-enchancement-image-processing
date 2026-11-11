"""U-Net evaluation on the test split and comparison with the classical pipeline (SPEC section 8).

Usage: python -m scripts.run_unet [evaluate] [figures]     (no argument = both)
Train first with: python -m scripts.train_unet

Outputs in results/:
    unet_test_per_slice.csv, unet_test_metrics.csv, unet_vs_classical.csv, unet_wilcoxon.csv
    unet_curves.png, unet_grid.png, unet_failures.png
"""
from __future__ import annotations

import sys

import cv2
import numpy as np
import pandas as pd
import torch

from scripts import common as C
from src import data, metrics as M, pipeline, unet

KINDS = list(unet.INPUT_KINDS)
NAMES = {"raw": "U-Net (raw input)", "enhanced": "U-Net (M1+M2 input)"}
COLORS = {"raw": C.PALETTE[0], "enhanced": C.PALETTE[1]}
METRICS = ["dice", "iou"]


def _upsample_mask(prob256: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    prob = cv2.resize(prob256, (data.SIZE, data.SIZE), interpolation=cv2.INTER_NEAREST)
    return prob > threshold


@torch.no_grad()
def predict_many(model, images256: np.ndarray, batch_size: int = 32) -> np.ndarray:
    device = next(model.parameters()).device
    out = []
    for k in range(0, len(images256), batch_size):
        x = torch.from_numpy(images256[k:k + batch_size])[:, None].to(device)
        out.append(torch.sigmoid(model(x).float())[:, 0].cpu().numpy())
    return np.concatenate(out)


def measure_inference(model, recs, kind: str, cfg: dict, n: int = 100) -> dict:
    """Mean seconds per 512x512 slice: classical preprocessing (enhanced only) and the network pass."""
    recs = recs[:n]
    inputs, prep = [], []
    for r in recs:
        x, s = M.timed(unet.make_input, r["image"], kind, cfg)
        inputs.append(x)
        prep.append(s)
    out = {"preprocess_s": float(np.mean(prep)) if kind == "enhanced" else 0.0}
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        model.to(dev)
        unet.predict(model, inputs[0])  # warm-up
        out[f"infer_s_{dev}"] = float(np.mean([M.timed(unet.predict, model, x)[1] for x in inputs]))
    out.setdefault("infer_s_cuda", np.nan)
    return out


def evaluate() -> pd.DataFrame:
    cfg = pipeline.load_best_params(C.RESULTS)
    ids = data.load_split()["test"]
    recs = data.load_dataset(ids=ids)
    device = unet.pick_device()
    rows, extra = [], {}
    for kind in KINDS:
        model = unet.load_model(C.RESULTS / f"unet_{kind}.pt", device)
        images, _ = unet.prepare_arrays(ids, kind, results_dir=C.RESULTS, workers=C.default_workers(), tag="test")
        probs = predict_many(model, images)
        for rec, prob in zip(recs, probs):
            pred = _upsample_mask(prob)
            rows.append({"id": rec["id"], "label": rec["label"], "method": kind,
                         "dice": M.dice(pred, rec["mask"]), "iou": M.iou(pred, rec["mask"]),
                         "pred_area": int(pred.sum()), "gt_area": int(rec["mask"].sum())})
        hist = pd.read_csv(C.RESULTS / f"unet_history_{kind}.csv")
        extra[kind] = {"epochs_run": int(len(hist)), "best_epoch": int(hist.loc[hist["val_dice"].idxmax(), "epoch"]),
                       "best_val_dice": float(hist["val_dice"].max()),
                       "train_seconds": float(hist["train_seconds_total"].iloc[0]),
                       "n_parameters": int(sum(p.numel() for p in model.parameters())),
                       **measure_inference(model, recs, kind, cfg)}
        print(f"[unet {kind}] {extra[kind]}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS / "unet_test_per_slice.csv", index=False)
    summary = C.summarize(df, ["method"], METRICS)
    summary = summary.merge(pd.DataFrame(extra).T.rename_axis("method").reset_index(), on="method", how="left")
    summary.to_csv(C.RESULTS / "unet_test_metrics.csv", index=False)

    pair = C.wilcoxon_vs_baseline(df, METRICS, "raw", ["id"])
    pair.to_csv(C.RESULTS / "unet_wilcoxon.csv", index=False)

    # one comparison table: classical pipeline (clean input) next to the two U-Nets
    pipe = pd.read_csv(C.RESULTS / "pipeline_test_metrics.csv")
    pipe = pipe[pipe["input"] == "clean"]
    classical = pd.DataFrame({
        "method": "classical " + pipe["config"], "group": pipe["group"], "n": pipe["n"],
        "roi_dice_mean": pipe["roi_dice_mean"], "roi_dice_std": pipe["roi_dice_std"],
        "whole_slice_dice_mean": pipe["whole_slice_dice_mean"], "whole_slice_dice_std": pipe["whole_slice_dice_std"],
        "uses_gt_box": "roi_dice only", "seconds_per_slice_cpu": pipe["runtime_s_mean"]})
    nets = pd.DataFrame({
        "method": summary["method"].map(NAMES), "group": summary["group"], "n": summary["n"],
        "roi_dice_mean": np.nan, "roi_dice_std": np.nan,
        "whole_slice_dice_mean": summary["dice_mean"], "whole_slice_dice_std": summary["dice_std"],
        "iou_mean": summary["iou_mean"], "iou_std": summary["iou_std"], "uses_gt_box": "no",
        "seconds_per_slice_cpu": summary["infer_s_cpu"].astype(float) + summary["preprocess_s"].astype(float),
        "seconds_per_slice_gpu": summary["infer_s_cuda"].astype(float) + summary["preprocess_s"].astype(float),
        "train_seconds": summary["train_seconds"]})
    table = pd.concat([classical, nets], ignore_index=True)
    table.to_csv(C.RESULTS / "unet_vs_classical.csv", index=False)
    print(table[table["group"] == "overall"].round(4).to_string(index=False), flush=True)
    return summary


# --------------------------------------------------------------------------- figures
def fig_curves():
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for kind in KINDS:
        h = pd.read_csv(C.RESULTS / f"unet_history_{kind}.csv")
        axes[0].plot(h["epoch"], h["train_loss"], color=COLORS[kind], lw=2, label=f"{NAMES[kind]}: train")
        axes[0].plot(h["epoch"], h["val_loss"], color=COLORS[kind], lw=2, ls="--", label=f"{NAMES[kind]}: val")
        axes[1].plot(h["epoch"], h["val_dice"], color=COLORS[kind], lw=2, label=NAMES[kind])
        best = h.loc[h["val_dice"].idxmax()]
        axes[1].plot(best["epoch"], best["val_dice"], "o", ms=8, color=COLORS[kind], mec="white", mew=2)
        axes[1].annotate(f"{best['val_dice']:.3f}", (best["epoch"], best["val_dice"]), textcoords="offset points",
                         xytext=(0, 9), ha="center", fontsize=8, color=C.INK_2)
    axes[0].set_title("BCE + Dice loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend(fontsize=8)
    axes[1].set_title("Validation Dice (marker: best epoch, weights kept)")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("mean val Dice")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return C.save_fig(fig, "unet_curves.png")


def _load_models():
    device = unet.pick_device()
    return {kind: unet.load_model(C.RESULTS / f"unet_{kind}.pt", device) for kind in KINDS}


def _mask_rows(axes, rows_spec, recs, cfg, models):
    seg = pipeline.seg_fn(cfg)
    titles = ["slice + GT", "classical: Otsu in GT box", "classical: whole slice", NAMES["raw"], NAMES["enhanced"]]
    for r, (label, sid) in enumerate(rows_spec):
        rec = recs[sid]
        img, mask = rec["image"], rec["mask"]
        final = pipeline.run(img, cfg)["morph"]
        preds = [None, M.roi_segment(final, mask, seg), M.whole_slice_segment(final, seg),
                 unet.predict_mask(models["raw"], unet.make_input(img, "raw", cfg)),
                 unet.predict_mask(models["enhanced"], unet.make_input(img, "enhanced", cfg))]
        for c, pred in enumerate(preds):
            note = "" if pred is None else f"Dice {M.dice(pred, mask):.2f}"
            title = (titles[c] if r == 0 else "") + ("\n" if r == 0 and note else "") + note
            C.show(axes[r, c], img, title or None)
            C.contour(axes[r, c], mask, lw=0.9)
            if pred is not None:
                C.contour(axes[r, c], pred, color=C.PRED_COLOR, lw=0.9)
        axes[r, 0].set_ylabel(label, fontsize=8)


def fig_grid():
    import matplotlib.pyplot as plt
    cfg = pipeline.load_best_params(C.RESULTS)
    examples = C.example_ids()
    recs = C.records_by_id(examples.values())
    fig, axes = plt.subplots(3, 5, figsize=(12.5, 7.9))
    _mask_rows(axes, [(f"{name}\n(slice {sid})", sid) for name, sid in examples.items()], recs, cfg, _load_models())
    fig.suptitle("Classical pipeline versus U-Net on one slice per tumor type (GT cyan, prediction orange)",
                 fontsize=10)
    fig.tight_layout()
    return C.save_fig(fig, "unet_grid.png")


def gain_summary() -> pd.DataFrame:
    """Dice per model split by tumor polarity, usable / failed / empty masks (results/unet_gain_summary.csv)."""
    df = pd.read_csv(C.RESULTS / "unet_test_per_slice.csv", dtype={"id": str})
    stats = pd.read_csv(C.RESULTS / "dataset_stats_per_slice.csv", dtype={"id": str}).set_index("id")
    rows = []
    for kind in KINDS:
        sub = df[df["method"] == kind].set_index("id")
        bright = stats["tumor_brighter_than_ring"].reindex(sub.index).astype(bool)
        rows.append({"method": kind, "dice_bright": float(sub.loc[bright, "dice"].mean()),
                     "dice_dark": float(sub.loc[~bright, "dice"].mean()),
                     "share_dice_ge_0.7": float((sub["dice"] >= 0.7).mean()),
                     "share_dice_lt_0.1": float((sub["dice"] < 0.1).mean()),
                     "share_empty_prediction": float((sub["pred_area"] == 0).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS / "unet_gain_summary.csv", index=False)
    return out


def fig_failures():
    import matplotlib.pyplot as plt
    cfg = pipeline.load_best_params(C.RESULTS)
    df = pd.read_csv(C.RESULTS / "unet_test_per_slice.csv", dtype={"id": str})
    summary = pd.read_csv(C.RESULTS / "unet_test_metrics.csv")
    overall = summary[summary["group"] == "overall"].set_index("method")["dice_mean"]
    best_kind = overall.idxmax()
    worst = df[df["method"] == best_kind].sort_values("dice").head(3)
    worst = worst.assign(tumor_type=worst["label"].map(data.LABEL_NAMES), model=best_kind)
    worst.to_csv(C.RESULTS / "unet_failure_cases.csv", index=False)
    recs = C.records_by_id(worst["id"])
    fig, axes = plt.subplots(3, 5, figsize=(12.5, 7.9))
    rows = [(f"slice {r.id} ({r.tumor_type})\n{NAMES[best_kind]} Dice {r.dice:.2f}", r.id) for r in worst.itertuples()]
    _mask_rows(axes, rows, recs, cfg, _load_models())
    fig.suptitle(f"U-Net failure cases: the three test slices with the lowest Dice of {NAMES[best_kind]}",
                 fontsize=10)
    fig.tight_layout()
    return C.save_fig(fig, "unet_failures.png")


def make_figures():
    C.setup_style()
    gain_summary()
    return [fig_curves(), fig_grid(), fig_failures()]


def main(argv=None):
    steps = (argv if argv is not None else sys.argv[1:]) or ["evaluate", "figures"]
    if "evaluate" in steps:
        evaluate()
    if "figures" in steps:
        for p in make_figures():
            print("wrote", p)


if __name__ == "__main__":
    main()
