*Owner: Emir Mehmet Kavalcı. Code: `src/m1_denoise.py`, `scripts/run_m1.py`, tests: `tests/test_m1.py`.*

**Methods.** `denoise(img, method, **params)` offers five filters:

- **Gaussian** (`sigma`): replaces each pixel by a Gaussian-weighted average of its neighbours. It is the linear baseline: it removes noise and blurs edges by the same amount.
- **Median** (`ksize`): replaces each pixel by the median of a k×k window. It is non-linear, keeps step edges better than a mean and is strongest against impulse noise.
- **Bilateral** (`sigma_color`, `sigma_space`; Tomasi and Manduchi 1998): a weighted average whose weights fall with spatial distance and also with intensity difference, so pixels across an edge contribute little.
- **Anisotropic diffusion** (`n_iter`, `kappa`, `gamma`; Perona and Malik 1990): an iterative diffusion that is slowed down where the local gradient is large. We implemented it ourselves in NumPy with the exponential conduction function g(x) = exp(−(x/κ)²), 4 neighbours and an explicit scheme (γ ≤ 0.25 for stability).
- **Non-local means** (`h`, `patch_size`, `patch_distance`; Buades et al. 2005): averages pixels whose surrounding patches look similar, even when they are far apart; `h` controls how fast the weight falls with patch distance. Manjón et al. (2010) showed that this idea works well on MR images and adapted it to spatially varying Rician noise; we use the standard version from scikit-image with one global `h`.

**Why synthetic noise.** PSNR and SSIM need a clean reference, so we add noise to the dataset slices: Gaussian noise and Rician noise, `sqrt((x + n1)² + n2²)` with `n1, n2 ~ N(0, σ)`, at σ ∈ {5, 10, 20} on the 0–255 scale. Rician noise is the noise model of magnitude MR images; it is not zero-mean in dark regions. The noise is seeded per (slice, σ, kind), so every method sees exactly the same noisy image.

**Tuning protocol.** For every method and every parameter combination of `PARAM_GRIDS` (68 combinations in total) each val slice is corrupted with the 6 noise conditions and denoised. The parameters with the highest mean PSNR over the 3 σ levels and both noise kinds are kept (one setting per method for all noise levels). Because this grid needs 408 denoising runs per slice, it was run on a random subset of 150 of the 449 val slices (seed 42), as SPEC allows; Modules 2 and 3 use all val slices.

**Test protocol.** The tuned filters are applied to the test slices under the same 6 conditions. The noisy image without denoising is the baseline; the clean image is listed as a reference for CNR and boundary sharpness. Runtime was measured sequentially in one process on all test slices (Gaussian noise, σ = 10).
