"""Shared helpers for the experiment scripts: parallel map, tables, statistics and figure style."""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src import data  # noqa: E402

RESULTS = REPO / "results"
RESULTS.mkdir(exist_ok=True)
GROUPS = ("overall", "meningioma", "glioma", "pituitary")

# Categorical palette in a fixed order (colour follows the method, never its rank).
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BASELINE_COLOR = "#898781"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e1e0d9"
GT_COLOR = "#00e5ff"      # ground-truth contour on grayscale images
PRED_COLOR = "#ffb000"    # predicted mask contour on grayscale images


# --------------------------------------------------------------------------- grids
def grid_combos(grid: dict) -> list[dict]:
    """All parameter combinations of a PARAM_GRIDS entry ({} gives one empty combination)."""
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def params_key(params: dict) -> str:
    """Stable string form of a parameter dict, used as a CSV column."""
    return json.dumps(params, sort_keys=True)


def load_json_str(text: str) -> dict:
    return json.loads(text)


# --------------------------------------------------------------------------- parallel
def default_workers() -> int:
    """Worker processes for the experiments; override with the TE_WORKERS environment variable."""
    if os.environ.get("TE_WORKERS"):
        return max(1, int(os.environ["TE_WORKERS"]))
    return max(1, min((os.cpu_count() or 2) - 2, 20))


def _init_worker() -> None:
    """One thread per worker process: the processes already use every core."""
    import cv2
    cv2.setNumThreads(1)


def parallel_map(fn, items, workers: int | None = None, label: str = "") -> list:
    """Map fn over items in worker processes (in order). workers=1 runs in this process."""
    items = list(items)
    workers = default_workers() if workers is None else workers
    every = max(1, len(items) // 10)
    t0 = time.perf_counter()
    out = []
    if workers <= 1 or len(items) <= 1:
        results = map(fn, items)
        pool = None
    else:
        pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker)
        results = pool.map(fn, items, chunksize=1)
    try:
        for k, res in enumerate(results):
            out.append(res)
            if label and (k + 1) % every == 0:
                print(f"  {label}: {k + 1}/{len(items)}  ({time.perf_counter() - t0:.0f} s)", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    return out


def flatten(list_of_lists) -> list:
    return [row for rows in list_of_lists for row in rows]


# --------------------------------------------------------------------------- tables
def add_label_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["tumor_type"] = df["label"].map(data.LABEL_NAMES)
    return df


def summarize(df: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    """Mean and std of every metric per `by` group, overall and per tumor type.

    Returns one row per (by..., group) with columns <metric>_mean, <metric>_std and n.
    """
    df = add_label_names(df)
    parts = []
    for group in GROUPS:
        sub = df if group == "overall" else df[df["tumor_type"] == group]
        if sub.empty:
            continue
        g = sub.groupby(by, sort=False)
        agg = g[metrics].agg(["mean", "std"])
        agg.columns = [f"{m}_{s}" for m, s in agg.columns]
        agg["n"] = g.size()
        agg = agg.reset_index()
        agg.insert(len(by), "group", group)
        parts.append(agg)
    return pd.concat(parts, ignore_index=True)


def wilcoxon_vs_baseline(df: pd.DataFrame, metrics: list[str], baseline: str, pair_cols: list[str],
                         method_col: str = "method", extra: dict | None = None) -> pd.DataFrame:
    """Paired two-sided Wilcoxon signed-rank test of every method against the baseline.

    Pairs are matched on pair_cols (for example the slice id). Reports the median and mean
    paired difference (method minus baseline), the statistic and the p-value.
    """
    rows = []
    base = df[df[method_col] == baseline].set_index(pair_cols)
    for method in [m for m in df[method_col].unique() if m != baseline]:
        cur = df[df[method_col] == method].set_index(pair_cols)
        idx = base.index.intersection(cur.index)
        for metric in metrics:
            a = cur.loc[idx, metric].to_numpy(dtype=float)
            b = base.loc[idx, metric].to_numpy(dtype=float)
            ok = np.isfinite(a) & np.isfinite(b)
            d = a[ok] - b[ok]
            row = {"method": method, "baseline": baseline, "metric": metric, "n": int(ok.sum()),
                   "mean_diff": float(d.mean()) if d.size else np.nan,
                   "median_diff": float(np.median(d)) if d.size else np.nan}
            if d.size and np.any(d != 0):
                res = stats.wilcoxon(a[ok], b[ok], zero_method="wilcox", alternative="two-sided")
                row.update(statistic=float(res.statistic), p_value=float(res.pvalue))
            else:
                row.update(statistic=np.nan, p_value=np.nan)
            row.update(extra or {})
            rows.append(row)
    return pd.DataFrame(rows)


def mean_std_table(df: pd.DataFrame, metrics: list[str], keep: list[str], digits: int = 3) -> pd.DataFrame:
    """Readable view of a summarize() table: one 'mean ± std' column per metric."""
    out = df[keep].copy().reset_index(drop=True)
    for m in metrics:
        mean, std = df[f"{m}_mean"].to_numpy(), df[f"{m}_std"].to_numpy()
        out[m] = [f"{a:.{digits}f} ± {b:.{digits}f}" if np.isfinite(a) else "n/a" for a, b in zip(mean, std)]
    return out


def save_json(obj, path) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


# --------------------------------------------------------------------------- examples
def example_ids(path=RESULTS / "example_ids.json") -> dict:
    """One fixed test slice per tumor type, used in every 3-row figure.

    For each type the test slice whose tumor area is the median of that type is chosen
    (a typical case, selected without looking at any method output).
    """
    path = Path(path)
    if path.exists():
        return load_json(path)
    split = data.load_split()
    recs = data.load_dataset(ids=split["test"])
    out = {}
    for label, name in data.LABEL_NAMES.items():
        sub = [r for r in recs if r["label"] == label]
        areas = np.array([r["mask"].sum() for r in sub])
        order = np.argsort(areas, kind="stable")
        out[name] = sub[int(order[len(order) // 2])]["id"]
    save_json(out, path)
    return out


def records_by_id(ids) -> dict:
    return {r["id"]: r for r in data.load_dataset(ids=list(ids))}


# --------------------------------------------------------------------------- figures
def setup_style() -> None:
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "axes.edgecolor": "#c3c2b7",
        "axes.labelcolor": INK_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "text.color": INK,
        "legend.frameon": False,
        "image.cmap": "gray",
        "image.interpolation": "nearest",
    })


def show(ax, img, title: str | None = None, vmin=0.0, vmax=1.0, cmap="gray") -> None:
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9)


def contour(ax, mask, color=GT_COLOR, lw=1.0, ls="-") -> None:
    mask = np.asarray(mask, dtype=float)
    if mask.any() and not mask.all():
        ax.contour(mask, levels=[0.5], colors=[color], linewidths=lw, linestyles=ls)


def crop_box(mask, pad: int = 45, min_size: int = 140) -> tuple[int, int, int, int]:
    """Square-ish window around the tumor for zoomed views (r0, r1, c0, c1)."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    rc, cc = (rows[0] + rows[-1]) // 2, (cols[0] + cols[-1]) // 2
    half = max(min_size, rows[-1] - rows[0] + 2 * pad, cols[-1] - cols[0] + 2 * pad) // 2
    h, w = mask.shape
    r0 = int(np.clip(rc - half, 0, max(h - 2 * half, 0)))
    c0 = int(np.clip(cc - half, 0, max(w - 2 * half, 0)))
    return r0, min(r0 + 2 * half, h), c0, min(c0 + 2 * half, w)


def save_fig(fig, name: str) -> Path:
    import matplotlib.pyplot as plt
    path = RESULTS / name
    fig.savefig(path)
    plt.close(fig)
    return path


def grouped_bars(ax, categories, series: dict, errors: dict | None = None, colors: dict | None = None,
                 ylabel: str = "", fmt: str | None = None) -> None:
    """Grouped bar chart: one group per category, one thin bar per series (fixed colour order)."""
    n = len(series)
    width = min(0.8 / n, 0.22)
    x = np.arange(len(categories))
    for k, (name, values) in enumerate(series.items()):
        offs = (k - (n - 1) / 2) * (width + 0.015)
        color = (colors or {}).get(name, PALETTE[k % len(PALETTE)])
        err = None if errors is None else errors.get(name)
        bars = ax.bar(x + offs, values, width, label=name, color=color, yerr=err,
                      error_kw={"elinewidth": 0.8, "ecolor": INK_2, "capsize": 1.5})
        if fmt:
            ax.bar_label(bars, fmt=fmt, fontsize=7, color=INK_2, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", length=0)
