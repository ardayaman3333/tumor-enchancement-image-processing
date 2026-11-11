"""Module 1 experiments: tuning on val, evaluation on test, figures (SPEC section 7).

Usage: python -m scripts.run_m1 [tune] [evaluate] [figures]     (no argument = all three)

Outputs in results/:
    m1_val_grid.csv, best_params_m1.json
    m1_test_per_slice.csv, m1_test_metrics.csv, m1_wilcoxon.csv, m1_runtime.csv
    m1_grid.png, m1_failures.png, m1_bars.png
"""
from __future__ import annotations

import sys
from functools import partial

import numpy as np
import pandas as pd

from scripts import common as C
from src import data, m1_denoise as m1, metrics as M

CONDITIONS = [(kind, sigma) for kind in data.NOISE_KINDS for sigma in data.NOISE_SIGMAS]
BASELINE = "noisy"
METRICS = ["psnr", "ssim", "cnr", "boundary_sharpness"]
COLORS = {BASELINE: C.BASELINE_COLOR, **{m: C.PALETTE[k] for k, m in enumerate(m1.METHODS)}}
SHOW = ("gaussian", 10)  # condition used in the image figures and for runtime
TUNE_SUBSET = 150        # random val slices (seed 42) used for the grid search; None = all val slices.
#                          The full grid is 68 combinations x 6 noise conditions per slice, which is
#                          too slow on all 449 val slices (SPEC allows a 150-slice subset).


def noisy_version(rec, kind, sigma):
    return data.add_noise(rec["image"], sigma, kind, rng=data.noise_rng(rec["id"], sigma, kind))


# --------------------------------------------------------------------------- tuning (val)
def _anisotropic_grid(noisy):
    """Yield (params, output) for the whole anisotropic grid.

    Diffusion is iterative, so the result after 10 iterations is obtained by continuing the
    5-iteration result for 5 more steps. This gives exactly the same images as calling
    denoise() for every n_iter separately and avoids repeating the early iterations.
    """
    grid = m1.PARAM_GRIDS["anisotropic"]
    for kappa in grid["kappa"]:
        for gamma in grid["gamma"]:
            cur, done = noisy, 0
            for n_iter in sorted(grid["n_iter"]):
                cur = m1.denoise(cur, "anisotropic", n_iter=n_iter - done, kappa=kappa, gamma=gamma)
                done = n_iter
                yield {"n_iter": n_iter, "kappa": kappa, "gamma": gamma}, cur


def _tune_slice(slice_id: str) -> list[dict]:
    rec = data.load_dataset(ids=[slice_id])[0]
    rows = []
    for kind, sigma in CONDITIONS:
        noisy = noisy_version(rec, kind, sigma)
        for method in m1.METHODS:
            if method == "anisotropic":
                candidates = _anisotropic_grid(noisy)
            else:
                candidates = ((p, m1.denoise(noisy, method, **p)) for p in C.grid_combos(m1.PARAM_GRIDS[method]))
            for params, out in candidates:
                rows.append({"id": slice_id, "kind": kind, "sigma": sigma, "method": method,
                             "params": C.params_key(params),
                             "psnr": M.psnr(rec["image"], out), "ssim": M.ssim(rec["image"], out)})
    return rows


def tune(n_slices: int | None = TUNE_SUBSET, workers: int | None = None) -> dict:
    """Grid search on the val split. Selection: mean PSNR over 3 sigma levels x 2 noise kinds."""
    ids = data.subset_ids(data.load_split()["val"], n_slices)
    print(f"[m1] tuning on {len(ids)} val slices", flush=True)
    df = pd.DataFrame(C.flatten(C.parallel_map(_tune_slice, ids, workers, "m1 tune")))

    overall = df.groupby(["method", "params"], sort=False)[["psnr", "ssim"]].mean()
    overall.columns = ["psnr_mean", "ssim_mean"]
    per_cond = df.pivot_table(index=["method", "params"], columns=["kind", "sigma"], values="psnr", aggfunc="mean")
    per_cond.columns = [f"psnr_{k}_{s}" for k, s in per_cond.columns]
    grid = overall.join(per_cond).reset_index()
    grid["n_slices"] = len(ids)
    grid = grid.sort_values(["method", "psnr_mean"], ascending=[True, False])
    grid.to_csv(C.RESULTS / "m1_val_grid.csv", index=False)

    best = {"selection_metric": "mean PSNR over sigma {5, 10, 20} x {gaussian, rician} on the val split",
            "n_val_slices": len(ids), "methods": {}}
    for method in m1.METHODS:
        row = grid[grid["method"] == method].iloc[0]
        best["methods"][method] = {"params": C.load_json_str(row["params"]),
                                   "val_psnr": float(row["psnr_mean"]), "val_ssim": float(row["ssim_mean"])}
    best["best_method"] = max(best["methods"], key=lambda m: best["methods"][m]["val_psnr"])
    best["best_params"] = best["methods"][best["best_method"]]["params"]
    C.save_json(best, C.RESULTS / "best_params_m1.json")
    print(f"[m1] best method on val: {best['best_method']} {best['best_params']}", flush=True)
    return best


# --------------------------------------------------------------------------- evaluation (test)
def _eval_slice(slice_id: str, best: dict) -> list[dict]:
    rec = data.load_dataset(ids=[slice_id])[0]
    clean, mask = rec["image"], rec["mask"]
    rows = []
    for kind, sigma in CONDITIONS:
        noisy = noisy_version(rec, kind, sigma)
        outputs = {"clean": clean, BASELINE: noisy}
        for method in m1.METHODS:
            outputs[method] = m1.denoise(noisy, method, **best["methods"][method]["params"])
        for method, out in outputs.items():
            rows.append({"id": slice_id, "label": rec["label"], "kind": kind, "sigma": sigma, "method": method,
                         "psnr": np.nan if method == "clean" else M.psnr(clean, out),
                         "ssim": M.ssim(clean, out),
                         "cnr": M.cnr(out, mask, original=clean),
                         "boundary_sharpness": M.boundary_sharpness(out, mask)})
    return rows


def measure_runtime(best: dict, ids: list[str]) -> pd.DataFrame:
    """Seconds per slice for every method, measured sequentially in this process."""
    kind, sigma = SHOW
    recs = data.load_dataset(ids=ids)
    noisy = [noisy_version(r, kind, sigma) for r in recs]
    rows = []
    for method in m1.METHODS:
        params = best["methods"][method]["params"]
        m1.denoise(noisy[0], method, **params)  # warm-up
        times = [M.timed(m1.denoise, x, method, **params)[1] for x in noisy]
        rows.append({"method": method, "runtime_s_mean": float(np.mean(times)),
                     "runtime_s_std": float(np.std(times)), "n": len(times)})
    return pd.DataFrame(rows)


def evaluate(workers: int | None = None) -> pd.DataFrame:
    best = C.load_json(C.RESULTS / "best_params_m1.json")
    ids = data.load_split()["test"]
    print(f"[m1] evaluating on {len(ids)} test slices", flush=True)
    df = pd.DataFrame(C.flatten(C.parallel_map(partial(_eval_slice, best=best), ids, workers, "m1 test")))
    df.to_csv(C.RESULTS / "m1_test_per_slice.csv", index=False)

    per_cond = C.summarize(df, ["method", "kind", "sigma"], METRICS)
    pooled = df.groupby(["id", "label", "method"], sort=False)[METRICS].mean().reset_index()
    all_cond = C.summarize(pooled, ["method"], METRICS)
    all_cond.insert(1, "kind", "all")
    all_cond.insert(2, "sigma", "all")
    summary = pd.concat([all_cond, per_cond], ignore_index=True)

    runtime = measure_runtime(best, ids)
    runtime.to_csv(C.RESULTS / "m1_runtime.csv", index=False)
    summary = summary.merge(runtime[["method", "runtime_s_mean"]], on="method", how="left")
    summary.to_csv(C.RESULTS / "m1_test_metrics.csv", index=False)

    tests = [C.wilcoxon_vs_baseline(pooled[pooled["method"] != "clean"], METRICS, BASELINE, ["id"],
                                    extra={"kind": "all", "sigma": "all"})]
    for kind, sigma in CONDITIONS:
        sub = df[(df["kind"] == kind) & (df["sigma"] == sigma) & (df["method"] != "clean")]
        tests.append(C.wilcoxon_vs_baseline(sub, METRICS, BASELINE, ["id"], extra={"kind": kind, "sigma": sigma}))
    pd.concat(tests, ignore_index=True).to_csv(C.RESULTS / "m1_wilcoxon.csv", index=False)
    print(all_cond[all_cond["group"] == "overall"].round(4).to_string(index=False), flush=True)
    return summary


# --------------------------------------------------------------------------- figures
def fig_grid(best: dict):
    import matplotlib.pyplot as plt
    kind, sigma = SHOW
    examples = C.example_ids()
    recs = C.records_by_id(examples.values())
    cols = ["clean", BASELINE] + list(m1.METHODS)
    fig, axes = plt.subplots(3, len(cols), figsize=(2.05 * len(cols), 6.6))
    for r, (name, sid) in enumerate(examples.items()):
        rec = recs[sid]
        noisy = noisy_version(rec, kind, sigma)
        r0, r1, c0, c1 = C.crop_box(rec["mask"])
        for c, col in enumerate(cols):
            if col == "clean":
                img, title = rec["image"], "clean"
            elif col == BASELINE:
                img, title = noisy, f"noisy\n{M.psnr(rec['image'], noisy):.1f} dB"
            else:
                img = m1.denoise(noisy, col, **best["methods"][col]["params"])
                title = f"{col}\n{M.psnr(rec['image'], img):.1f} dB"
            C.show(axes[r, c], img[r0:r1, c0:c1], title if r == 0 or col != "clean" else None)
            C.contour(axes[r, c], rec["mask"][r0:r1, c0:c1], lw=0.7)
        axes[r, 0].set_ylabel(f"{name}\n(slice {sid})", fontsize=9)
    fig.suptitle(f"Module 1: tumor-centred crops, {kind} noise sigma = {sigma}, tuned parameters "
                 "(GT contour in cyan, PSNR of the full slice)", fontsize=10)
    fig.tight_layout()
    return C.save_fig(fig, "m1_grid.png")


def failure_table(best: dict) -> pd.DataFrame:
    """PSNR gain of the best method over the noisy baseline per test slice at the SHOW condition."""
    kind, sigma = SHOW
    df = pd.read_csv(C.RESULTS / "m1_test_per_slice.csv", dtype={"id": str})
    df = df[(df["kind"] == kind) & (df["sigma"] == sigma)]
    wide = df.pivot(index="id", columns="method", values="psnr")
    gain = (wide[best["best_method"]] - wide[BASELINE]).rename("psnr_gain").sort_values(ascending=False)
    base = df[df["method"] == BASELINE][["id", "label", "psnr"]].rename(columns={"psnr": "psnr_noisy"})
    out = gain.reset_index().merge(base, on="id")
    out["tumor_type"] = out["label"].map(data.LABEL_NAMES)
    stats_path = C.RESULTS / "dataset_stats_per_slice.csv"
    if stats_path.exists():  # share of exactly-black background pixels per slice
        stats = pd.read_csv(stats_path, dtype={"id": str})[["id", "background_fraction"]]
        out = out.merge(stats, on="id", how="left")
    return out


def gain_summary(best: dict) -> pd.DataFrame:
    """Numbers used in the analysis text: how often each method helps and what drives the gain.

    Writes results/m1_gain_summary.csv with one row per method: share of test slices whose PSNR,
    SSIM and CNR (mean over all noise conditions) improve over the noisy input, and for the SHOW
    condition the correlation between the PSNR gain and the black-background share of the slice.
    """
    kind, sigma = SHOW
    df = pd.read_csv(C.RESULTS / "m1_test_per_slice.csv", dtype={"id": str})
    df = df[df["method"] != "clean"]
    pooled = df.groupby(["id", "method"])[METRICS].mean().reset_index()
    shown = df[(df["kind"] == kind) & (df["sigma"] == sigma)].pivot(index="id", columns="method", values="psnr")
    stats = pd.read_csv(C.RESULTS / "dataset_stats_per_slice.csv", dtype={"id": str}).set_index("id")
    background = stats["background_fraction"].reindex(shown.index)
    rows = []
    for method in m1.METHODS:
        row = {"method": method}
        for metric in ("psnr", "ssim", "cnr"):
            wide = pooled.pivot(index="id", columns="method", values=metric)
            row[f"share_{metric}_improved"] = float((wide[method] > wide[BASELINE]).mean())
        gain = shown[method] - shown[BASELINE]
        row["psnr_gain_min"] = float(gain.min())
        row["psnr_gain_max"] = float(gain.max())
        row["corr_psnr_gain_vs_background"] = float(np.corrcoef(gain, background)[0, 1])
        rows.append(row)
    out = pd.DataFrame(rows)
    out["corr_noisy_psnr_vs_background"] = float(np.corrcoef(shown[BASELINE], background)[0, 1])
    out.to_csv(C.RESULTS / "m1_gain_summary.csv", index=False)
    return out


def per_sigma_summary() -> pd.DataFrame:
    """What one global setting costs each method (VAL split, results/m1_per_sigma_best.csv).

    For every method and noise condition: the best PSNR any grid setting reaches on that condition
    alone, the PSNR of the selected compromise setting, and the difference. These are val numbers
    from m1_val_grid.csv and are used only to explain the ranking, not as test results.
    """
    grid = pd.read_csv(C.RESULTS / "m1_val_grid.csv")
    rows = []
    for method, sub in grid.groupby("method", sort=False):
        chosen = sub.loc[sub["psnr_mean"].idxmax()]
        for kind, sigma in CONDITIONS:
            col = f"psnr_{kind}_{sigma}"
            top = sub.loc[sub[col].idxmax()]
            rows.append({"method": method, "kind": kind, "sigma": sigma, "best_params_for_condition": top["params"],
                         "val_psnr_best_for_condition": float(top[col]),
                         "val_psnr_selected_setting": float(chosen[col]),
                         "loss_from_one_setting": float(top[col] - chosen[col])})
    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS / "m1_per_sigma_best.csv", index=False)
    return out


def fig_failures(best: dict):
    import matplotlib.pyplot as plt
    kind, sigma = SHOW
    method = best["best_method"]
    table = failure_table(best)
    picks = pd.concat([table.head(3).assign(case="best"), table.tail(3).iloc[::-1].assign(case="worst")])
    picks.to_csv(C.RESULTS / "m1_failure_cases.csv", index=False)
    recs = C.records_by_id(picks["id"])
    fig, axes = plt.subplots(len(picks), 4, figsize=(9.6, 2.45 * len(picks)))
    for r, row in enumerate(picks.itertuples()):
        rec = recs[row.id]
        noisy = noisy_version(rec, kind, sigma)
        den = m1.denoise(noisy, method, **best["methods"][method]["params"])
        r0, r1, c0, c1 = C.crop_box(rec["mask"])
        C.show(axes[r, 0], rec["image"], "clean, full slice" if r == 0 else None)
        C.contour(axes[r, 0], rec["mask"], lw=0.8)
        C.show(axes[r, 1], noisy[r0:r1, c0:c1], "noisy (tumor crop)" if r == 0 else None)
        C.contour(axes[r, 1], rec["mask"][r0:r1, c0:c1], lw=0.7)
        C.show(axes[r, 2], den[r0:r1, c0:c1], f"{method} (tumor crop)" if r == 0 else None)
        C.contour(axes[r, 2], rec["mask"][r0:r1, c0:c1], lw=0.7)
        C.show(axes[r, 3], np.abs(den - rec["image"]), "|denoised - clean|" if r == 0 else None,
               vmin=0, vmax=0.08, cmap="magma")
        axes[r, 0].set_ylabel(f"{row.case} #{r % 3 + 1}: slice {row.id}\n{row.tumor_type}, "
                              f"{row.psnr_gain:+.2f} dB", fontsize=8)
    fig.suptitle(f"Module 1 failure analysis: largest and smallest PSNR gain of {method} over the noisy input "
                 f"({kind}, sigma = {sigma})", fontsize=10)
    fig.tight_layout()
    return C.save_fig(fig, "m1_failures.png")


def fig_bars():
    import matplotlib.pyplot as plt
    df = pd.read_csv(C.RESULTS / "m1_test_metrics.csv")
    df = df[(df["group"] == "overall") & (df["kind"] != "all") & (df["method"] != "clean")]
    methods = [BASELINE] + list(m1.METHODS)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True)
    for r, metric in enumerate(["psnr", "ssim"]):
        for c, kind in enumerate(data.NOISE_KINDS):
            sub = df[df["kind"] == kind]
            series = {m: [float(sub[(sub["method"] == m) & (sub["sigma"].astype(int) == s)][f"{metric}_mean"].iloc[0])
                          for s in data.NOISE_SIGMAS] for m in methods}
            C.grouped_bars(axes[r, c], [f"sigma = {s}" for s in data.NOISE_SIGMAS], series, colors=COLORS,
                           ylabel="PSNR (dB)" if metric == "psnr" else "SSIM",
                           fmt="%.1f" if metric == "psnr" else "%.2f")
            axes[r, c].set_title(f"{metric.upper()} on the test split, {kind} noise")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(methods), bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout()
    return C.save_fig(fig, "m1_bars.png")


def make_figures():
    C.setup_style()
    best = C.load_json(C.RESULTS / "best_params_m1.json")
    gain_summary(best)
    per_sigma_summary()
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
