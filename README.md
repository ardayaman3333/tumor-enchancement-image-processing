# Enhancement of Tumor Regions in Brain MRI

Image Processing course project, topic 1: *Enhancement of Tumor Regions in Medical Images*.

Team: Arda Yaman, Emir Mehmet Kavalcı, Oğuz Ülgen, Deniz Değirmenci, Emirhan Çolakoğlu.

## Overview

We make tumor regions in T1-weighted contrast-enhanced brain MRI slices more visible with classical image processing, and we measure the effect with the expert tumor masks of the dataset.

- **Module 1, noise reduction:** Gaussian, median, bilateral, Perona-Malik anisotropic diffusion (our own NumPy implementation) and non-local means.
- **Module 2, contrast and histogram:** percentile stretching, gamma correction, histogram equalization, CLAHE and the two CLAHE/HE hybrids.
- **Module 3, morphology and thresholding:** top-hat, multi-scale top-hat and morphological-gradient enhancement, Otsu and adaptive thresholding, mask clean-up.
- **Module 4, interface:** an ipywidgets panel with method and parameter controls, four side-by-side views and live metrics.
- **Full pipeline** M1 → M2 → M3 with an ablation, and a **U-Net trained by us from scratch** as the AI-based comparison (no pretrained model).

All methods are compared on the same patient-wise test split (470 slices from 35 patients). Parameters are tuned on the val split only. Everything is shown in one notebook: [`notebooks/main.ipynb`](notebooks/main.ipynb). The technical specification the code follows is [`SPEC.md`](SPEC.md).

## Running from the submitted files

The course submission contains `main.ipynb`, this README and the video. The notebook is saved with all outputs, so every table and figure can be read without running it. To run it, the notebook also needs the code (`src/`, `scripts/`) and the result tables (`results/`), which are in the repository https://github.com/ardayaman3333/tumor-enchancement-image-processing. You do not have to download them by hand:

- **Colab (easiest):** upload `main.ipynb` to Google Colab and choose *Runtime → Run all*. The first code cell clones the repository and installs the requirements, and the notebook downloads the dataset (about 880 MB) itself.
- **Local Jupyter:** clone the repository, follow [Setup](#setup) below and open `notebooks/main.ipynb`.

## Data source and license

**Figshare Brain Tumor Dataset** by Jun Cheng: 3064 T1-weighted contrast-enhanced slices from 233 patients (708 meningioma, 1426 glioma, 930 pituitary tumor) with a manually traced tumor mask for every slice.

- Download: https://figshare.com/articles/dataset/brain_tumor_dataset/1512427
- DOI: [10.6084/m9.figshare.1512427](https://doi.org/10.6084/m9.figshare.1512427)
- License: CC BY 4.0

The data are not in this repository (`data/raw/` is git-ignored). `scripts/download_data.py` downloads the four zip archives (about 880 MB), checks their md5 sums and extracts the 3064 `.mat` files into `data/raw/`. You can also download `brainTumorDataPublic_*.zip` by hand and unzip them there.

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
```

```bash
.venv\Scripts\activate
```

(on Linux or macOS: `source .venv/bin/activate`)

```bash
pip install -r requirements.txt
```

On a machine with an NVIDIA GPU install the CUDA build of PyTorch first, for example `pip install torch --index-url https://download.pytorch.org/whl/cu124`. A GPU is only needed to retrain the U-Net; everything else runs on the CPU.

```bash
python scripts/download_data.py
```

```bash
pytest
```

## How to run

1. Open `notebooks/main.ipynb` in Jupyter (or in Colab: the first cell clones this repository from `REPO_URL`) and run all cells from top to bottom.
2. With the default `RERUN_EXPENSIVE = False` the notebook loads the tables in `results/` and redraws every figure from the data and the tuned parameters. This takes a few minutes.
3. With `RERUN_EXPENSIVE = True` every grid search, every test evaluation and both U-Net trainings are repeated and all files in `results/` are regenerated. See the run times below.

The same steps can be run from the command line, in this order:

```bash
python scripts/prepare_split.py
python -m scripts.make_data_overview
python -m scripts.run_m1
python -m scripts.run_m2
python -m scripts.run_m3
python -m scripts.run_pipeline
python -m scripts.train_unet
python -m scripts.run_unet
python -m scripts.make_panel_examples
```

**Run times** measured on a laptop with an Intel i7-14700HX (20 cores), 32 GB RAM and an NVIDIA RTX 4070 Laptop GPU:

| Step | Time |
|---|---|
| Notebook with `RERUN_EXPENSIVE = False` (loads tables, redraws all figures) | about 35 s |
| `scripts.run_m1` (grid search on 150 val slices, test evaluation, figures) | about 35 min |
| `scripts.run_m2` | about 2 min |
| `scripts.run_m3` | about 3 min |
| `scripts.run_pipeline` | about 1 min |
| `scripts.train_unet` (two models, GPU) | about 27 min (631 s + 905 s of training, plus preparing the inputs) |
| `scripts.run_unet` | about 2 min |

We did not measure the full re-run on Colab; with 2 CPU cores the classical grid searches will take several hours. The experiment scripts use up to 20 worker processes; set the environment variable `TE_WORKERS` to a smaller number on a machine with little memory.

## Project structure

```
README.md, SPEC.md, requirements.txt, pytest.ini
data/raw/                 the .mat files (git-ignored)
data/split.json           patient-wise train / val / test split (seed 42), committed
src/data.py               loading, resizing, split, synthetic noise
src/metrics.py            all metrics, background ring, ROI helpers
src/m1_denoise.py         Module 1
src/m2_contrast.py        Module 2
src/m3_morph.py           Module 3
src/pipeline.py           chains M1 -> M2 -> M3 with the tuned parameters
src/unet.py               U-Net model, training, prediction
src/interface.py          Module 4 (ipywidgets panel)
scripts/                  download, split, experiments (tuning, test evaluation, figures), U-Net training
tests/                    pytest tests, one file per src module (synthetic arrays, no dataset needed)
notebooks/main.ipynb      the single results notebook
results/                  CSV tables, PNG figures, best_params_m1/m2/m3.json (U-Net weights are git-ignored)
contrib/m1_emir/          Emir's independent Module 1 study (own code, notebook with outputs, tables and figures)
docs/                     video script, final requirement check, presentation slides
```

## Results summary

All numbers are means over the 470 test slices (`results/*_test_metrics.csv`). Parameters were tuned on the val split only.

| Part | Reference | Result with the tuned method | Other methods |
|---|---|---|---|
| Module 1, noise reduction (PSNR / SSIM, mean over Gaussian and Rician noise, σ = 5, 10, 20) | noisy input 28.22 dB / 0.513 | **bilateral 32.89 dB / 0.734** | median 32.73, Gaussian 32.70, anisotropic 32.20, NLM 32.16 dB |
| Module 2, contrast (CNR, tumor versus ring) | unprocessed 1.445 | **gamma (γ = 1.5) 1.595** | CLAHE 1.446, HE 1.322, CLAHE→HE 1.350, HE→CLAHE 1.362 (but tumor contrast 0.172 → 0.269) |
| Module 3, morphology (ROI Dice, Otsu inside the GT box + 20 px) | Otsu on the original 0.514 | gradient 0.483 (best enhancement on val, **worse than the reference**) | top-hat 0.478, multi-scale top-hat 0.461; adaptive threshold on the original 0.545 |
| Pipeline ablation (ROI Dice / CNR) | raw 0.514 / 1.445 | +M1 0.527 / 1.518, +M1+M2 0.499 / 1.680, +M1+M2+M3 0.468 / 1.575 | whole-slice Dice without a box: 0.073 (raw), 0.027 (full) |
| U-Net, trained from scratch (Dice / IoU, no box) | classical whole-slice Dice 0.073 | **raw input 0.717 / 0.611**, M1+M2 input 0.718 / 0.619 (difference not significant, p = 0.26) | |

Main findings:

- Denoising works on every test slice; with one setting for all noise levels the bilateral filter is best and takes 1.6 ms per slice.
- CLAHE and the HE hybrids raise contrast and boundary sharpness but also the texture around the tumor, so the CNR does not improve. Only gamma correction raises the CNR, and only for tumors brighter than their surroundings.
- No morphological enhancement improves threshold segmentation, and chaining the best method of every module gives a higher CNR but a lower ROI Dice than no processing.
- Half of the glioma test slices have a tumor darker than its surroundings; this polarity explains most failures of the classical methods.
- The U-Net finds and segments the tumor without a box (Dice 0.72); classical enhancement of its input does not change its accuracy significantly.
- ROI Dice uses the ground-truth bounding box (a semi-supervised evaluation of separability). Whole-slice Dice and the U-Net numbers use no ground-truth information.

Limitations: one public dataset of 2D T1-weighted contrast-enhanced slices, synthetic noise for Module 1, ROI-based evaluation, no clinical validation. Details and failure cases are in the notebook.

## Team contributions

| Name | Module | Files | Notebook section | Outputs |
|---|---|---|---|---|
| Emir Mehmet Kavalcı | Module 1: noise reduction | `src/m1_denoise.py`, `scripts/run_m1.py`, `tests/test_m1.py`; independent study in `contrib/m1_emir/` | 2 | `results/m1_*.csv`, `best_params_m1.json`, `m1_grid.png`, `m1_bars.png`, `m1_failures.png`; `contrib/m1_emir/outputs/` |
| Oğuz Ülgen | Module 2: contrast and histogram | `src/m2_contrast.py`, `scripts/run_m2.py`, `tests/test_m2.py` | 3 | `results/m2_*.csv`, `best_params_m2.json`, `m2_grid.png`, `m2_histograms.png`, `m2_bars.png`, `m2_failures.png` |
| Deniz Değirmenci | Module 3: morphology and thresholding | `src/m3_morph.py`, `scripts/run_m3.py`, `tests/test_m3.py` | 4 | `results/m3_*.csv`, `best_params_m3.json`, `m3_grid.png`, `m3_bars.png`, `m3_failures.png` |
| Arda Yaman | Module 4: interface; shared test set and metrics; pipeline and U-Net coordination | `src/interface.py`, `src/data.py`, `src/metrics.py`, `src/pipeline.py`, `src/unet.py`, `scripts/` (split, pipeline, U-Net, panel), matching tests | 0, 1, 5, 6, 7, 8 | `data/split.json`, `results/data_overview.png`, `pipeline_*.csv/png`, `unet_*.csv/png`, `panel_example_*.png`, README |
| Emirhan Çolakoğlu | Presentation of failure cases, limitations and changes from the interim plan; video editing | – | 8 (limitations) | Slides 17–18 of `docs/presentation.pptx`, final video |

Emirhan Çolakoğlu joined the team later, with the instructor's approval; his part is the presentation and video work above.

`contrib/m1_emir/` holds Emir's independent Module 1 study (own code, README, notebook and outputs). It uses its own patient-wise split and selects by SSIM, so its numbers are reported there and not mixed into `results/`; notebook section 2 explains how it relates to the shared Module 1 results. To re-run it, make the dataset visible as `contrib/m1_emir/data/` (for example a junction or symlink to `data/raw/`) and run `Module1_Noise_Reduction.ipynb` from that folder; with `RERUN = False` it reuses the saved CSV results.

## Citation

Dataset:

- J. Cheng, "Brain tumor dataset," Figshare, 2017, doi: 10.6084/m9.figshare.1512427 (CC BY 4.0).
- J. Cheng et al., "Enhanced performance of brain tumor classification via tumor region augmentation and partition," PLoS ONE, vol. 10, no. 10, e0140381, 2015, doi: 10.1371/journal.pone.0140381.

## References

1. J. Cheng et al., "Enhanced performance of brain tumor classification via tumor region augmentation and partition," PLoS ONE, vol. 10, no. 10, e0140381, 2015, doi: 10.1371/journal.pone.0140381. Dataset: J. Cheng, "Brain tumor dataset," Figshare, doi: 10.6084/m9.figshare.1512427.
2. B. H. Menze et al., "The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)," IEEE Trans. Med. Imaging, vol. 34, no. 10, pp. 1993–2024, 2015.
3. S. M. Pizer et al., "Adaptive histogram equalization and its variations," Comput. Vision, Graphics, and Image Processing, vol. 39, no. 3, pp. 355–368, 1987.
4. J. V. Manjón, P. Coupé, L. Martí-Bonmatí, D. L. Collins, and M. Robles, "Adaptive non-local means denoising of MR images with spatially varying noise levels," J. Magn. Reson. Imaging, vol. 31, no. 1, pp. 192–203, 2010.
5. H. Hassanpour et al., "Using morphological transforms to enhance the contrast of medical images," Egyptian J. Radiology and Nuclear Medicine, vol. 46, no. 2, pp. 481–489, 2015.
6. S. Saifullah et al., "Comparative analysis of image enhancement techniques for brain tumor segmentation: contrast, histogram, and hybrid approaches," E3S Web of Conferences, vol. 501, 01020, 2024.
7. A. Buades, B. Coll, and J.-M. Morel, "A non-local algorithm for image denoising," in Proc. IEEE CVPR, 2005.
8. C. Tomasi and R. Manduchi, "Bilateral filtering for gray and color images," in Proc. IEEE ICCV, 1998.
9. P. Perona and J. Malik, "Scale-space and edge detection using anisotropic diffusion," IEEE Trans. Pattern Anal. Mach. Intell., vol. 12, no. 7, pp. 629–639, 1990.
10. N. Otsu, "A threshold selection method from gray-level histograms," IEEE Trans. Syst., Man, Cybern., vol. 9, no. 1, pp. 62–66, 1979.
11. Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, "Image quality assessment: from error visibility to structural similarity," IEEE Trans. Image Process., vol. 13, no. 4, pp. 600–612, 2004.
12. K. Zuiderveld, "Contrast limited adaptive histogram equalization," in Graphics Gems IV, Academic Press, 1994.
13. O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," in Proc. MICCAI, 2015.
