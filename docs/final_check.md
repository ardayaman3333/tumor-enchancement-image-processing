# Final check against the instructor's requirements

Written as a strict grader, 11 November 2026, against the repository as it is (README, `notebooks/main.ipynb`, `src/`, `tests/`, `results/`, `docs/`). Verified on that day: `pytest` passes (86 tests); the notebook runs top to bottom from a clean kernel with `RERUN_EXPENSIVE = False` in about 35 s without errors; `python -m scripts.check_numbers` finds every one of the 303 decimal numbers quoted in the notebook text and the README in a summary file of `results/`.

## 1. Requirement table

| # | Requirement | Status | Evidence | What to fix |
|---|---|---|---|---|
| 1 | A specific problem is defined with input images, expected output and the evaluation method | **met** | Notebook title cell (problem, input, output, evaluation); section 1 metric table; README "Overview" | Nothing |
| 2 | Dataset obtained online under an appropriate license, source cited | **met** | README "Data source and license" and "Citation" (Figshare, DOI 10.6084/m9.figshare.1512427, CC BY 4.0, Cheng et al. 2015); notebook section 1; `scripts/download_data.py` (md5-checked download) | Say the license and citation aloud in the video (script section 2 does) |
| 3 | Methods compared on the same test images; successful and unsuccessful examples shown; causes of errors explained | **met** | `data/split.json` (one patient-wise test set of 470 slices for every method); notebook sections 2 to 5 with tables per method and tumor type, Wilcoxon tests, `m1/m2/m3/pipeline_failures.png` and a failure analysis paragraph each; `*_gain_summary.csv` | Be ready to defend three weak points: the M1 grid was tuned on 150 of 449 val slices; four tuned optima lie on the edge of their grid (bilateral, anisotropic, γ = 1.5, adaptive block size 101); the Wilcoxon tests treat slices of one patient as independent |
| 4 | An AI-based method is compared with the classical methods and the model is explained; running a ready-made model alone is not enough | **met** | `src/unet.py` (own definition, trained from scratch, no pretrained weights); notebook section 6 (architecture, loss, training setup, comparison table, failure cases); `results/unet_*.csv`; `unet_curves.png` | The weights are git-ignored, so a reader must retrain (about 27 min on a laptop GPU) to redraw the U-Net figures; the saved figures are in `results/`. The M1+M2 model used all 40 epochs and is not fully converged: say so if asked |
| 5 | Every student has a clearly identifiable part, provides evidence (commits, notebook section, outputs) and can present and answer questions on it | **partly** | Identifiable parts: one source file, one test file, one script, one notebook section and one set of result files per module; contribution table in notebook section 8 and README | **The commit history does not show individual work.** All commits were made on one day under one git identity on `main`; there are no member branches (`m1-denoise`, `m2-contrast`, `m3-morph`, `m4-interface`). The repository cannot prove that Emir, Oğuz and Deniz did or understand their modules. Each member must work through their own module (read the code, re-run the script, change something real, commit it under their own name) and be able to answer the questions in section 2 below without notes |
| 6 | The presentation includes a contribution table with each student's name, assigned task and outputs | **partly** | Table text in `docs/video_script.md` section 9, notebook section 8, README | The slide itself does not exist yet. Build it from the table |
| 7 | Video no longer than 10 minutes, uploaded by 16 December 2026 | **missing** | `docs/video_script.md`: script with a 566-second budget (1202 words at 130 words per minute) | Record, check the length (hard limit 10:00), upload before 16 December 2026 |
| 8 | Submission includes the code/notebook (.ipynb), a short README explaining how to run the project, the video, and states the data source | **partly** | `notebooks/main.ipynb`, README ("Setup", "How to run", data source) | Video missing. The repository has no remote yet: create the GitHub repository, push, and set `REPO_URL` in the first notebook cell. The Colab path (clone, install, download) was written but **not run on Colab**; test it once before submitting |
| 9 | Any major change from the interim plan is briefly explained in the final presentation | **partly** | Notebook section 8 "Change from the interim plan"; video script section 8 | It must be said in the video. Changes to name: ROI-based Dice (ground-truth box + 20 px) instead of a plain Otsu overlap; the AI-based method (open in the plan) is a U-Net; 15 slices of 256×256 resized to 512×512. Also different from the plan: the test set has 470 slices (the plan said about 150 to 300) |

**Against the grading weights**

- *Implemented project and comparison (35%):* strong. All planned methods are implemented, tested and compared on one test set with statistics; negative results are reported as negative.
- *Individual contribution (25%):* the largest risk, see row 5. The artefacts are separable per person, the history is not.
- *Presentation and individual questions (20%):* nothing is recorded yet. The script fits the limit only if the optional sentences are skipped.

## 2. Five likely questions per team member

Answers are short and use our own numbers (test split unless stated).

### Emir Mehmet Kavalcı (Module 1)

1. **Why did the bilateral filter win?** With one setting for all noise levels it has the best mean PSNR (32.89 dB) and SSIM (0.734) and loses least from the compromise (0.92 dB at σ = 5 and 0.60 dB at σ = 20 on val).
2. **Is NLM really worse than a Gaussian filter?** Only under our protocol. Tuned for σ = 5 alone it reaches 40.56 dB on val, the best of all methods; with the single selected `h` it reaches 37.30 dB.
3. **What is Rician noise and why is it harder?** The magnitude of a complex signal with Gaussian noise in both channels, `sqrt((x+n1)² + n2²)`. It is not zero-mean in dark regions, and smoothing cannot remove a bias: at σ = 20 the filters reach 23.5 to 24.0 dB instead of about 30.
4. **Why does the CNR of NLM exceed the CNR of the clean image?** 1.505 against 1.445: NLM smooths the ring below the texture of the clean image. Its boundary sharpness (0.394) is below the clean value (0.418), so this is over-smoothing, not extra information.
5. **How did you make sure every filter saw the same noise?** The generator is seeded per slice, σ and noise kind (`data.noise_rng`), and the same noisy image is passed to every method.

### Oğuz Ülgen (Module 2)

1. **Which method is best and by how much?** Gamma with γ = 1.5: CNR 1.445 → 1.595 (p = 4·10⁻²⁷). No other method raises the mean CNR.
2. **Why do CLAHE and HE not improve the CNR?** They raise contrast (0.172 → 0.209 for CLAHE, 0.269 for HE→CLAHE) and the ring standard deviation (+21% and +63%) together.
3. **Why does gamma > 1 help when it darkens the image?** It stretches bright intensities and compresses dark ones. Bright tumors move away from a ring that gets smoother (ring std 0.125 → 0.116). For tumors darker than their ring it hurts: 32% improved against 79% for bright tumors.
4. **Does your result agree with Saifullah et al. (2024)?** Not with CNR. With Otsu Dice inside the box, CLAHE→HE has the highest mean (0.546 against 0.520), but the difference is not significant (p = 0.51).
5. **How much does each method alter the image?** SSIM against the original: stretch 0.921, CLAHE 0.833, gamma 0.718, HE 0.434, hybrids 0.31 to 0.35.

### Deniz Değirmenci (Module 3)

1. **Did any morphological enhancement help?** No. ROI Dice: Otsu on the original 0.514, gradient 0.483, top-hat 0.478, multi-scale top-hat 0.461, all significantly lower.
2. **Then what is the use of top-hat?** It raises boundary sharpness most (0.418 → 0.673). It is a sharpening tool for a reader, not a preprocessing step for a threshold.
3. **Why an ROI box?** Whole-slice Dice is 0.073 for every variant because the threshold returns the skull. The box isolates the effect of enhancement on separability. It is semi-supervised and we say so.
4. **What decides whether the threshold works?** Tumor polarity: Dice 0.633 for tumors brighter than their ring, 0.129 for darker ones. Per type: meningioma 0.852, pituitary 0.624, glioma 0.287.
5. **Why is the adaptive threshold better?** It thresholds at a local mean instead of one global level and has fewer complete failures (Dice < 0.1 on 9.1% of the slices against 16.8%).

### Arda Yaman (Module 4, shared work, pipeline, U-Net)

1. **How do you prevent test leakage?** Patient-wise split by `PID` with an assertion that no patient is in two splits; every parameter is tuned on val; the U-Net early-stops on val; test slices are used once for the reported numbers.
2. **Why is the full pipeline worse than the raw image for Dice?** Each stage was tuned for its own metric. Gamma raises the CNR to 1.680 but lowers Dice for dark tumors; the gradient brightens skull edges inside the box. ROI Dice: 0.514 raw, 0.527 +M1, 0.499 +M1+M2, 0.468 full.
3. **Explain your U-Net.** Four encoder levels (two 3×3 convolutions with batch norm and ReLU, then max-pooling; 32 to 256 channels), a 512-channel bottleneck, four decoder levels with transposed convolutions and skip connections, a 1×1 output convolution with sigmoid; BCE + Dice loss; 7.8 million parameters.
4. **Is U-Net against Otsu a fair comparison?** Whole-slice Dice 0.073 against 0.717 is fair in the information used but the classical side has no localisation step. That is why we also report the classical result with the ground-truth box (0.527 at best), which the U-Net still exceeds without a box.
5. **How does the panel stay in sync with the modules?** `interface.param_specs` builds the sliders from each module's `PARAM_GRIDS`; `interface.render` is a pure function that calls `pipeline.run` and the metric functions, and it is unit-tested.

## 3. Claims in the notebook that are not supported by a number in `results/`

Every quoted number is traceable (`scripts/check_numbers.py`). The following statements are explanations or expectations, not measurements. They are worded as such in the notebook; do not present them as results.

| Where | Statement | Why it is not a measured result |
|---|---|---|
| Module 1, failure analysis | The remaining error sits on the skull, scalp and thin vessels | Read off the error maps in `m1_failures.png`; no per-structure error was computed |
| Module 2, limits | The CNR would probably keep rising with γ > 1.5 | Outside our grid, not tested |
| Module 3, analysis 3 | A radius-25 top-hat brightens vessels, gyri and the skull rim, not only the tumor | Follows from the definition of the operator and from `m3_grid.png`; supported indirectly by the CNR drop (1.445 → 1.322) |
| Module 3, analysis 4 | The gradient adds a band about 10 px wide around every edge | Follows from the structuring element radius (5); the measured fact is the lower sharpness on the contour (0.373) |
| Pipeline and Module 3, failure analyses | Otsu selects the skull because the gradient brightens strong edges | Seen in the three failure cases of each figure; not quantified over the test set |
| U-Net, analysis 3 | A network can learn a smoothing filter and an intensity curve itself, so fixed preprocessing adds little | A plausible explanation of the non-significant difference (p = 0.26); we ran no experiment that tests it |
| U-Net, analysis 5 | Test Dice below val Dice is the expected gap for other patients | An interpretation of 0.717 against 0.754, not tested |
| README | The classical grid searches will take several hours on Colab | Not measured; extrapolated from the local run times |

## 4. Before submitting

1. Each member works through their own module and makes their own commits (requirement 5).
2. Create the GitHub repository, push, set `REPO_URL` in the notebook, and run the notebook once on Colab.
3. Build the slides (contribution table, change-from-plan slide, U-Net slide) from `docs/video_script.md`.
4. Record the video, check that it is under 10:00, upload before 16 December 2026.
5. Fill in the group number.
