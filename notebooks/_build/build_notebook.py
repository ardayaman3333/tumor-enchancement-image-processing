"""Builds notebooks/main.ipynb. Analysis texts live in analysis/*.md next to this script."""
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TEXT = HERE / "analysis"

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


def text(name):
    return (TEXT / f"{name}.md").read_text(encoding="utf-8")


# ============================================================================ title
md(text("00_title"))

# ============================================================================ 0 setup
md("## 0 Setup")
code('''
# --- configuration -------------------------------------------------------------------------
RERUN_EXPENSIVE = False   # True: repeat every grid search, test evaluation and the U-Net training
                          # (about 1 hour on a 28-thread laptop with a GPU, several hours on Colab)
DOWNLOAD_DATA = True      # download the Figshare dataset (about 880 MB) if data/raw/ is empty
REPO_URL = ""             # on Colab: set this to the GitHub URL of the repository
''')
code('''
import os, subprocess, sys
from pathlib import Path


def find_repo():
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "SPEC.md").exists() and (p / "src").is_dir():
            return p
    return None


REPO = find_repo()
if REPO is None and REPO_URL:                      # clean Colab runtime: clone the repository
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "tumor-enhancement"], check=True)
    REPO = Path("tumor-enhancement").resolve()
assert REPO is not None, "Open this notebook from inside the repository, or set REPO_URL."
os.chdir(REPO)
sys.path.insert(0, str(REPO))
if "google.colab" in sys.modules:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
print("repository:", REPO)
''')
code('''
import json, random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import Image, Markdown, display

from scripts import common as C
from scripts import make_data_overview, run_m1, run_m2, run_m3, run_pipeline, run_unet, train_unet
from src import data, interface, m1_denoise, m2_contrast, m3_morph, metrics, pipeline, unet

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
C.setup_style()
pd.set_option("display.max_colwidth", 80)

RESULTS = REPO / "results"
N_FILES = len(list((REPO / "data" / "raw").glob("*.mat")))
if N_FILES < 3064 and DOWNLOAD_DATA:
    subprocess.run([sys.executable, "scripts/download_data.py"], check=True)
    N_FILES = len(list((REPO / "data" / "raw").glob("*.mat")))
HAVE_DATA = N_FILES == 3064
HAVE_WEIGHTS = all((RESULTS / f"unet_{k}.pt").exists() for k in unet.INPUT_KINDS)


def show_png(name):
    display(Image(filename=str(RESULTS / name)))


def show_table(df, digits=3):
    display(df.style.format(precision=digits).hide(axis="index"))


def overall(df):
    return df[df["group"] == "overall"].drop(columns="group")


print(f"data available: {HAVE_DATA} ({N_FILES} files) | U-Net weights available: {HAVE_WEIGHTS} | "
      f"device: {unet.pick_device()} | RERUN_EXPENSIVE = {RERUN_EXPENSIVE}")
''')
md(text("00_setup_note"))

# ============================================================================ 1 data
md("## 1 Data and split")
md(text("01_data"))
code('''
if HAVE_DATA:
    split_table = make_data_overview.split_table()       # recomputed from the .mat files and data/split.json
else:
    split_table = pd.read_csv(RESULTS / "split_summary.csv")
show_table(split_table)

split = data.load_split()
if HAVE_DATA:                                             # the split must be patient-wise
    data.assert_no_pid_overlap(data.load_dataset(with_images=False), split)
    print("no patient id appears in two splits")
''')
code('''
print("Tumor size, black background and tumor polarity per split and tumor type (results/dataset_stats.csv)")
if HAVE_DATA and RERUN_EXPENSIVE:
    make_data_overview.dataset_stats()
show_table(pd.read_csv(RESULTS / "dataset_stats.csv"))
''')
md(text("01_stats_note"))
code('''
if HAVE_DATA:
    make_data_overview.fig_overview()
show_png("data_overview.png")
''')
md(text("01_metrics"))

# ============================================================================ 2 module 1
md("## 2 Module 1: noise reduction")
md(text("02_m1_methods"))
code('''
if RERUN_EXPENSIVE:
    run_m1.tune()        # grid search on the val split  -> m1_val_grid.csv, best_params_m1.json
    run_m1.evaluate()    # tuned methods on the test split -> m1_test_metrics.csv, m1_wilcoxon.csv

best_m1 = C.load_json(RESULTS / "best_params_m1.json")
print("selection:", best_m1["selection_metric"], "| val slices:", best_m1["n_val_slices"])
show_table(pd.DataFrame([{"method": m, "tuned params": json.dumps(v["params"]), "val PSNR (dB)": v["val_psnr"],
                          "val SSIM": v["val_ssim"]} for m, v in best_m1["methods"].items()]))
print("best method on val:", best_m1["best_method"])
''')
code('''
m1 = pd.read_csv(RESULTS / "m1_test_metrics.csv")
m1_all = overall(m1[m1["kind"] == "all"])
print("Test split, mean ± std over slices (each slice averaged over 3 sigma levels x 2 noise kinds)")
view = C.mean_std_table(m1_all, run_m1.METRICS, ["method"])
view["runtime (s/slice)"] = m1_all["runtime_s_mean"].map(lambda v: "" if pd.isna(v) else f"{v:.4f}").to_numpy()
display(view.style.hide(axis="index"))
''')
code('''
print("Mean PSNR (dB) per noise kind and sigma, test split")
cond = overall(m1[(m1["kind"] != "all") & (m1["method"] != "clean")])
show_table(cond.pivot(index="method", columns=["kind", "sigma"], values="psnr_mean")
           .loc[["noisy", *m1_denoise.METHODS]].reset_index(), digits=2)

print("Mean PSNR (dB) per tumor type (all conditions)")
per_type = m1[(m1["kind"] == "all") & (m1["method"] != "clean")]
show_table(per_type.pivot(index="method", columns="group", values="psnr_mean")
           .loc[["noisy", *m1_denoise.METHODS], list(C.GROUPS)].reset_index(), digits=2)
''')
code('''
print("Paired Wilcoxon signed-rank test versus the noisy baseline (per-slice means over all conditions)")
w1 = pd.read_csv(RESULTS / "m1_wilcoxon.csv")
show_table(w1[w1["kind"] == "all"][["method", "metric", "n", "mean_diff", "median_diff", "p_value"]]
           .assign(p_value=lambda d: d["p_value"].map("{:.2e}".format)))
''')
code('''
if HAVE_DATA:
    run_m1.make_figures()
for name in ("m1_grid.png", "m1_bars.png", "m1_failures.png"):
    show_png(name)
show_table(pd.read_csv(RESULTS / "m1_failure_cases.csv"))
print("How often each method helps, and what drives the PSNR gain (results/m1_gain_summary.csv)")
show_table(pd.read_csv(RESULTS / "m1_gain_summary.csv"))
''')
md(text("02_m1_analysis"))

# ============================================================================ 3 module 2
md("## 3 Module 2: contrast and histogram methods")
md(text("03_m2_methods"))
code('''
if RERUN_EXPENSIVE:
    run_m2.tune()
    run_m2.evaluate()

best_m2 = C.load_json(RESULTS / "best_params_m2.json")
print("selection:", best_m2["selection_metric"], "| val slices:", best_m2["n_val_slices"],
      "| unprocessed val CNR:", round(best_m2["baseline_val_cnr"], 3))
show_table(pd.DataFrame([{"method": m, "tuned params": json.dumps(v["params"]), "val CNR": v["val_cnr"],
                          "val tumor contrast": v["val_tumor_contrast"]} for m, v in best_m2["methods"].items()]))
print("best method on val:", best_m2["best_method"])
''')
code('''
m2 = pd.read_csv(RESULTS / "m2_test_metrics.csv")
print("Test split, mean ± std over slices")
view = C.mean_std_table(overall(m2), run_m2.METRICS, ["method"])
view["runtime (s/slice)"] = overall(m2)["runtime_s_mean"].map(lambda v: "" if pd.isna(v) else f"{v:.4f}").to_numpy()
display(view.style.hide(axis="index"))

print("Mean CNR per tumor type")
show_table(m2.pivot(index="method", columns="group", values="cnr_mean")
           .loc[["original", *m2_contrast.METHODS], list(C.GROUPS)].reset_index())
''')
code('''
print("Paired Wilcoxon signed-rank test versus the unprocessed image")
w2 = pd.read_csv(RESULTS / "m2_wilcoxon.csv")
show_table(w2[w2["metric"].isin(["cnr", "tumor_contrast", "boundary_sharpness", "ring_std"])]
           [["method", "metric", "n", "mean_diff", "median_diff", "p_value"]]
           .assign(p_value=lambda d: d["p_value"].map("{:.2e}".format)))
''')
code('''
if HAVE_DATA:
    run_m2.make_figures()
for name in ("m2_grid.png", "m2_histograms.png", "m2_bars.png", "m2_failures.png"):
    show_png(name)
show_table(pd.read_csv(RESULTS / "m2_failure_cases.csv"))
print("CNR change split by tumor polarity: bright = tumor brighter than its ring (results/m2_gain_summary.csv)")
show_table(pd.read_csv(RESULTS / "m2_gain_summary.csv"))
''')
md(text("03_m2_analysis"))

# ============================================================================ 4 module 3
md("## 4 Module 3: morphology and thresholding")
md(text("04_m3_methods"))
code('''
if RERUN_EXPENSIVE:
    run_m3.tune()
    run_m3.evaluate()

best_m3 = C.load_json(RESULTS / "best_params_m3.json")
print("selection:", best_m3["selection_metric"], "| val slices:", best_m3["n_val_slices"])
show_table(pd.DataFrame([{"variant": m, "tuned params": json.dumps(v["params"]), "val roi_dice": v["val_roi_dice"]}
                         for m, v in best_m3["methods"].items()]))
print("best enhancement on val:", best_m3["best_method"])
''')
code('''
m3 = pd.read_csv(RESULTS / "m3_test_metrics.csv")
print("Test split, mean ± std over slices")
view = C.mean_std_table(overall(m3), run_m3.METRICS, ["method"])
view["runtime (s/slice)"] = overall(m3)["runtime_s_mean"].map("{:.4f}".format).to_numpy()
display(view.style.hide(axis="index"))

print("Mean roi_dice per tumor type")
show_table(m3.pivot(index="method", columns="group", values="roi_dice_mean")
           .loc[run_m3.VARIANTS, list(C.GROUPS)].reset_index())
''')
code('''
print("Paired Wilcoxon signed-rank test versus Otsu on the unprocessed image")
w3 = pd.read_csv(RESULTS / "m3_wilcoxon.csv")
show_table(w3[["method", "metric", "n", "mean_diff", "median_diff", "p_value"]]
           .assign(p_value=lambda d: d["p_value"].map("{:.2e}".format)))
''')
code('''
if HAVE_DATA:
    run_m3.make_figures()
for name in ("m3_grid.png", "m3_bars.png", "m3_failures.png"):
    show_png(name)
show_table(pd.read_csv(RESULTS / "m3_failure_cases.csv"))
print("ROI Dice split by tumor polarity, usable and failed masks (results/m3_gain_summary.csv)")
show_table(pd.read_csv(RESULTS / "m3_gain_summary.csv"))
''')
md(text("04_m3_analysis"))

# ============================================================================ 5 pipeline
md("## 5 Full pipeline")
md(text("05_pipeline_intro"))
code('''
if RERUN_EXPENSIVE:
    run_pipeline.evaluate()

cfg = pipeline.load_best_params(RESULTS)
for stage in pipeline.STAGES:
    print(f"{stage.upper()}: {cfg[stage]['method']} {cfg[stage]['params']}")
print("segmentation:", cfg["segment"], "| clean_mask:", cfg["clean"])

pl = pd.read_csv(RESULTS / "pipeline_test_metrics.csv")
for which in run_pipeline.INPUTS:
    print(f"\\nTest split, {which} input, mean ± std over slices")
    sub = overall(pl[pl["input"] == which])
    view = C.mean_std_table(sub, run_pipeline.METRICS, ["config"])
    view["runtime (s/slice)"] = sub["runtime_s_mean"].map("{:.4f}".format).to_numpy()
    display(view.style.hide(axis="index"))
''')
code('''
print("Mean roi_dice per tumor type (clean input)")
show_table(pl[pl["input"] == "clean"].pivot(index="config", columns="group", values="roi_dice_mean")
           .loc[run_pipeline.CONFIGS, list(C.GROUPS)].reset_index())

print("Paired Wilcoxon signed-rank test of each configuration versus the previous one (and full versus raw)")
wp = pd.read_csv(RESULTS / "pipeline_wilcoxon.csv")
show_table(wp[["input", "method", "baseline", "metric", "mean_diff", "median_diff", "p_value"]]
           .rename(columns={"method": "config"}).assign(p_value=lambda d: d["p_value"].map("{:.2e}".format)))
''')
code('''
if HAVE_DATA:
    run_pipeline.make_figures()
for name in ("pipeline_ablation.png", "pipeline_stages.png", "pipeline_failures.png"):
    show_png(name)
show_table(pd.read_csv(RESULTS / "pipeline_failure_cases.csv"))
print("ROI Dice split by tumor polarity, usable and failed masks (results/pipeline_gain_summary.csv)")
show_table(pd.read_csv(RESULTS / "pipeline_gain_summary.csv"))
''')
md(text("05_pipeline_analysis"))

# ============================================================================ 6 U-Net
md("## 6 U-Net comparison (AI-based method)")
md(text("06_unet_methods"))
code('''
if RERUN_EXPENSIVE:
    train_unet.main([])      # trains both models from scratch (seed 42) and saves weights + history
    run_unet.evaluate()

summary = unet.build_unet(32)
print(f"U-Net parameters: {sum(p.numel() for p in summary.parameters()):,}")
un = pd.read_csv(RESULTS / "unet_test_metrics.csv")
print("Test split, mean ± std over slices (predictions upsampled to 512x512, threshold 0.5)")
view = C.mean_std_table(un, ["dice", "iou"], ["method", "group", "n"])
display(view.style.hide(axis="index"))
show_table(overall(un)[["method", "epochs_run", "best_epoch", "best_val_dice", "train_seconds", "preprocess_s",
                        "infer_s_cpu", "infer_s_cuda"]], digits=4)
''')
code('''
print("Classical pipeline versus U-Net on the test split (all tumor types)")
cmp_table = pd.read_csv(RESULTS / "unet_vs_classical.csv")
show_table(overall(cmp_table)[["method", "roi_dice_mean", "whole_slice_dice_mean", "iou_mean", "uses_gt_box",
                               "seconds_per_slice_cpu", "seconds_per_slice_gpu", "train_seconds"]], digits=4)

print("Whole-slice Dice per tumor type")
show_table(cmp_table.pivot(index="method", columns="group", values="whole_slice_dice_mean")
           .loc[list(dict.fromkeys(cmp_table["method"])), list(C.GROUPS)].reset_index())

print("Paired Wilcoxon signed-rank test: U-Net on M1+M2 input versus U-Net on raw input")
show_table(pd.read_csv(RESULTS / "unet_wilcoxon.csv")[["method", "baseline", "metric", "n", "mean_diff",
                                                         "median_diff", "p_value"]], digits=4)
''')
code('''
if HAVE_DATA and HAVE_WEIGHTS:
    run_unet.make_figures()
for name in ("unet_curves.png", "unet_grid.png", "unet_failures.png"):
    show_png(name)
show_table(pd.read_csv(RESULTS / "unet_failure_cases.csv"))
''')
md(text("06_unet_analysis"))

# ============================================================================ 7 interface
md("## 7 Interface (Module 4)")
md(text("07_interface"))
code('''
if HAVE_DATA:
    records = data.load_dataset(with_images=False)       # metadata only; slices are loaded on demand
    panel = interface.launch_panel(records, split["test"])
else:
    print("The dataset is not available, so the live panel is skipped. Screenshots are shown below.")
''')
code('''
for name in ("panel_example_1.png", "panel_example_2.png", "panel_example_3.png"):
    show_png(name)
''')

# ============================================================================ 8 conclusions
md("## 8 Conclusions")
code(text("08_conclusions_code"))
md(text("08_conclusions"))
md(text("08_static_tail"))

nb.cells = cells
out = REPO / "notebooks" / "main.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out, "with", len(cells), "cells")
