# Module 1 – Preprocessing and Noise Reduction

Topic 1: Enhancement of Tumor Regions in Medical Images · Owner: Emir Mehmet Kavalcı (240610049)

Compares five classical denoising filters (Gaussian, median, bilateral, Perona–Malik anisotropic diffusion, non-local means) on brain MRI slices with synthetic Gaussian and Rician noise, and selects the filter used as input to Module 2.

## Files
| File | Content |
|---|---|
| `module1_denoising.py` | data loading, test split, noise models, filters, metrics, `denoise()` for Module 2 |
| `Module1_Noise_Reduction.ipynb` | experiments, tables, figures, selection |
| `requirements.txt` | Python packages |

## Data
Figshare Brain Tumor Dataset, J. Cheng — CC BY 4.0 — https://doi.org/10.6084/m9.figshare.1512427

Download the four `brainTumorDataPublic_*.zip` files, extract them into a folder named `data/` next to the notebook (sub-folders are fine).

## Run
```bash
pip install -r requirements.txt
jupyter notebook Module1_Noise_Reduction.ipynb     # Run All
```
Runtime: about 5–15 minutes on a laptop (parallel; set `N_JOBS = 1` in the config cell if multiprocessing causes problems).

## Outputs (`outputs/`)
- `test_ids.csv` — common test set for the whole group (patient-wise split)
- `module1/best_config.json` — selected filter and tuned parameters
- `module1/*.csv` — tuning results, per-slice test results, summary tables, Wilcoxon tests, failure cases
- `module1/figures/*.png` — figures for the report and the video

## Use in other modules
```python
import module1_denoising as m1
img, mask, label = m1.load_slice(path)
den = m1.denoise(img, "outputs/module1/best_config.json")
```
