# Enhancement of Tumor Regions in Brain MRI

Image Processing course project, topic 1: *Enhancement of Tumor Regions in Medical Images*.

Team: Arda Yaman, Emir Mehmet Kavalcı, Oğuz Ülgen, Deniz Değirmenci.

## Overview

We make tumor regions in T1-weighted contrast-enhanced brain MRI slices more visible with classical image processing, and we measure the effect with the expert tumor masks of the dataset.

- **Module 1, noise reduction:** Gaussian, median, bilateral, Perona-Malik anisotropic diffusion (our own NumPy implementation) and non-local means.
- **Module 2, contrast and histogram:** percentile stretching, gamma correction, histogram equalization, CLAHE and the two CLAHE/HE hybrids.
- **Module 3, morphology and thresholding:** top-hat, multi-scale top-hat and morphological-gradient enhancement, Otsu and adaptive thresholding, mask clean-up.
- **Module 4, interface:** an ipywidgets panel with method and parameter controls, four side-by-side views and live metrics.
- **Full pipeline** M1 → M2 → M3 with an ablation, and a **U-Net trained by us from scratch** as the AI-based comparison (no pretrained model).

All methods are compared on the same patient-wise test split (470 slices from 35 patients). Parameters are tuned on the val split only. Everything is shown in one notebook: [`notebooks/main.ipynb`](notebooks/main.ipynb). The technical specification the code follows is [`SPEC.md`](SPEC.md).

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

1. Open `notebooks/main.ipynb` in Jupyter (or in Colab: set `REPO_URL` in the first cell to this repository's URL) and run all cells from top to bottom.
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

RUNTIMES_PLACEHOLDER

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
```

## Results summary

RESULTS_PLACEHOLDER

## Team contributions

TEAM_PLACEHOLDER

## Citation

Dataset:

- J. Cheng, "Brain tumor dataset," Figshare, 2017, doi: 10.6084/m9.figshare.1512427 (CC BY 4.0).
- J. Cheng et al., "Enhanced performance of brain tumor classification via tumor region augmentation and partition," PLoS ONE, vol. 10, no. 10, e0140381, 2015, doi: 10.1371/journal.pone.0140381.

## References

REFERENCES_PLACEHOLDER
