*Owner: Oğuz Ülgen. Code: `src/m2_contrast.py`, `scripts/run_m2.py`, tests: `tests/test_m2.py`.*

**Methods.** `enhance(img, method, **params)` offers six methods. The input is the original slice (no synthetic noise).

- **Linear stretching** (`p_low`, `p_high`): maps the `p_low` percentile to 0 and the `p_high` percentile to 1 and clips the rest.
- **Gamma correction** (`gamma`): `out = in^gamma`. γ < 1 brightens dark regions, γ > 1 darkens them and spreads the bright intensities.
- **Global histogram equalization (HE)**: maps every gray level through the normalised cumulative histogram of the whole image, so that the output histogram is as flat as possible. One mapping is used for the whole image, so large homogeneous regions (here the black background: 9% of a test slice in the median and 23% for gliomas, `results/dataset_stats.csv`) dominate the mapping and local detail is ignored (Pizer et al. 1987).
- **CLAHE** (`clip_limit`, `tile_grid`; Pizer et al. 1987, Zuiderveld 1994): equalization is computed per tile, the tile histogram is clipped at `clip_limit` and the excess is redistributed, which limits how much noise in flat regions can be amplified; neighbouring tile mappings are blended bilinearly.
- **Hybrids**: `clahe_he` (CLAHE, then HE) and `he_clahe` (HE, then CLAHE). Saifullah et al. (2024) reported that a CLAHE-HE hybrid gave the best U-Net segmentation on this dataset, so we test both orders.

HE and CLAHE work on an 8-bit quantisation of the slice (256 bins), as in OpenCV.

**Tuning protocol.** For every method and parameter combination (65 combinations) we compute the mean CNR between tumor and ring on all 449 val slices and keep the best setting per method. The ring is always defined on the original image.

**Test protocol.** Tuned methods against the unprocessed image: CNR, tumor contrast, boundary sharpness, SSIM against the original (how strongly the image is altered), the standard deviation inside the ring before and after (noise amplification; `ring_std` on the percentile-rescaled image, `ring_std_raw` on the output as is) and runtime.
