def best_row(df, column, higher=True):
    row = df.loc[df[column].idxmax() if higher else df[column].idxmin()]
    return row


m1o = overall(m1[(m1["kind"] == "all") & ~m1["method"].isin(["clean", "noisy"])])
m1_noisy = overall(m1[(m1["kind"] == "all") & (m1["method"] == "noisy")]).iloc[0]
m2o = overall(m2[m2["method"] != "original"])
m2_base = overall(m2[m2["method"] == "original"]).iloc[0]
m3o = overall(m3[m3["method"] != "none+otsu"])
m3_base = overall(m3[m3["method"] == "none+otsu"]).iloc[0]
plo = overall(pl[pl["input"] == "clean"]).set_index("config")
uno = overall(un).set_index("method")

rows = []
r = best_row(m1o, "psnr_mean")
rows.append(["Remove noise, highest fidelity (PSNR)", r["method"], f"{r['psnr_mean']:.2f} dB",
             f"noisy input {m1_noisy['psnr_mean']:.2f} dB", "m1_test_metrics.csv"])
r = best_row(m1o, "ssim_mean")
rows.append(["Remove noise, best structure (SSIM)", r["method"], f"{r['ssim_mean']:.3f}",
             f"noisy input {m1_noisy['ssim_mean']:.3f}", "m1_test_metrics.csv"])
r = best_row(m1o, "runtime_s_mean", higher=False)
rows.append(["Remove noise, fastest", r["method"], f"{1000 * r['runtime_s_mean']:.1f} ms/slice",
             f"PSNR {r['psnr_mean']:.2f} dB", "m1_test_metrics.csv"])
r = best_row(m2o, "cnr_mean")
rows.append(["Raise tumor CNR", r["method"], f"{r['cnr_mean']:.3f}",
             f"unprocessed {m2_base['cnr_mean']:.3f}", "m2_test_metrics.csv"])
r = best_row(m2o, "tumor_contrast_mean")
rows.append(["Raise tumor-to-ring contrast", r["method"], f"{r['tumor_contrast_mean']:.3f}",
             f"unprocessed {m2_base['tumor_contrast_mean']:.3f}", "m2_test_metrics.csv"])
r = best_row(m2o, "boundary_sharpness_mean")
rows.append(["Sharpen the tumor boundary (contrast methods)", r["method"], f"{r['boundary_sharpness_mean']:.3f}",
             f"unprocessed {m2_base['boundary_sharpness_mean']:.3f}", "m2_test_metrics.csv"])
r = best_row(m3o, "roi_dice_mean")
rows.append(["Separate the tumor inside a given box (ROI Dice)", r["method"], f"{r['roi_dice_mean']:.3f}",
             f"Otsu on the original {m3_base['roi_dice_mean']:.3f}", "m3_test_metrics.csv"])
r = best_row(m3o, "boundary_sharpness_mean")
rows.append(["Sharpen the tumor boundary (morphology)", r["method"], f"{r['boundary_sharpness_mean']:.3f}",
             f"unprocessed {m3_base['boundary_sharpness_mean']:.3f}", "m3_test_metrics.csv"])
best_cfg = plo["roi_dice_mean"].idxmax()
rows.append(["Best classical configuration for ROI Dice", best_cfg, f"{plo.loc[best_cfg, 'roi_dice_mean']:.3f}",
             f"raw {plo.loc['raw', 'roi_dice_mean']:.3f}", "pipeline_test_metrics.csv"])
best_net = uno["dice_mean"].idxmax()
rows.append(["Find and segment the tumor without a box", run_unet.NAMES[best_net], f"Dice {uno.loc[best_net, 'dice_mean']:.3f}",
             f"best classical whole-slice Dice {plo['whole_slice_dice_mean'].max():.3f}", "unet_test_metrics.csv"])

conclusions = pd.DataFrame(rows, columns=["Goal", "Best method", "Test result", "Reference", "Source (results/)"])
conclusions.to_csv(RESULTS / "conclusions_table.csv", index=False)
display(conclusions.style.hide(axis="index"))
