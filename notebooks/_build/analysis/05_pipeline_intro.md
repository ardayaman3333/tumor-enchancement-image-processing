*Owner: Arda Yaman. Code: `src/pipeline.py`, `scripts/run_pipeline.py`, tests: `tests/test_pipeline.py`.*

`pipeline.run(img, cfg)` chains the three modules: **M1** (denoise) → **M2** (contrast) → **M3** (morphological enhancement, then threshold and `clean_mask`). Every stage can be switched off. `pipeline.load_best_params` reads the winner of each module from `results/best_params_m1/m2/m3.json`, so the pipeline uses exactly the parameters tuned on the val split; nothing is tuned again here.

**Ablation.** Four configurations, each adding one stage, are compared on the test split:

| Configuration | Stages |
|---|---|
| `raw` | none (Otsu on the unprocessed slice) |
| `+M1` | denoising |
| `+M1+M2` | denoising and contrast |
| `+M1+M2+M3` | denoising, contrast and morphological enhancement |

For every configuration the final image is thresholded with Otsu and cleaned. We report ROI Dice (threshold inside the GT box + 20 px), whole-slice Dice (no box), CNR, boundary sharpness and the runtime of `pipeline.run`.

**Stress test.** Everything is repeated with Gaussian noise (σ = 10) added to the input slice, to see whether denoising pays off when the input is visibly noisy. The ring for CNR is always defined on the clean original.

**Statistics.** Paired Wilcoxon signed-rank tests compare each configuration with the previous one, and the full pipeline with `raw`.
