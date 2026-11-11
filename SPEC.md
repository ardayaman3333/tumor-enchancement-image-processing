# SPEC: Enhancement of Tumor Regions in Brain MRI

## 1. Goal
University Image Processing project (topic 1: Enhancement of Tumor Regions in Medical Images).
Make tumor regions in T1-weighted contrast-enhanced brain MRI slices more visible using classical image processing methods, compare the methods on the same test slices with tumor-specific metrics computed from ground-truth masks, add a U-Net trained by us as an AI-based comparison, and provide an interactive side-by-side comparison panel.
Deliverables: one Jupyter notebook (notebooks/main.ipynb) that shows all results, a README (how to run + data source), and code in src/. The 10-minute video is made separately.

## 2. Hard rules
- Python 3.10+. Libraries: numpy, scipy, scikit-image, opencv-python, matplotlib, pandas, h5py, ipywidgets, pytest, torch (U-Net only).
- No pretrained models. The U-Net is trained from scratch on our training split.
- Images are float32 grayscale in [0, 1], shape (512, 512), unless stated otherwise. Masks are bool arrays of the same shape.
- Random seed is 42 everywhere (numpy, torch, split).
- No test leakage: parameters are tuned only on the train/val splits. Final numbers are reported only on the test split.
- The function signatures in section 6 are a contract between team members. Do not rename them or change argument order. New parameters may only be added as keyword arguments with defaults.
- Every module has pytest tests in tests/ using small synthetic arrays (no dataset needed).
- Every claim in code comments or analysis text must be supported by a number in results/. Do not invent results.
- Cite the dataset: J. Cheng, Brain tumor dataset, Figshare, doi 10.6084/m9.figshare.1512427 (CC BY 4.0), and J. Cheng et al., PLoS ONE 10(10), 2015.

## 3. Dataset
Figshare Brain Tumor Dataset (Cheng): 3064 slices, 233 patients, three tumor types.
- Files are MATLAB .mat (v7.3, HDF5), read with h5py. Each file holds a struct cjdata with fields: label (1 meningioma, 2 glioma, 3 pituitary), PID (patient id), image, tumorBorder, tumorMask. VERIFY the field names and label coding on a real file before writing the loader, and report any difference.
- Some slices are 256x256. Resize everything to 512x512 (bilinear for images, nearest for masks).
- Normalize each image to [0, 1] by min-max (or divide by max, check dtype) and store as float32.
- Raw files go in data/raw/ (git-ignored).
- Split: patient-wise (by PID), seed 42, 70% train / 15% val / 15% test, roughly balanced by label. Save the split as data/split.json (lists of slice ids) and COMMIT it, so everyone uses the same test set. Assert that no PID appears in two splits.
- Synthetic noise is used only for denoising metrics (Module 1): Gaussian and Rician noise with sigma in {5, 10, 20} on the 0-255 scale, i.e. sigma/255 in [0, 1] units. Rician: sqrt((x + n1)^2 + n2^2) with n1, n2 ~ N(0, sigma). Clip to [0, 1].

## 4. Repo layout
  README.md, SPEC.md, requirements.txt, .gitignore
  data/raw/ (ignored), data/split.json
  src/__init__.py
  src/data.py          loading, resizing, split, synthetic noise
  src/metrics.py       all metrics, ring mask, ROI helper
  src/m1_denoise.py    Module 1
  src/m2_contrast.py   Module 2
  src/m3_morph.py      Module 3
  src/pipeline.py      chains M1 -> M2 -> M3 using tuned params
  src/unet.py          AI-based comparison (model, training, prediction)
  src/interface.py     Module 4 (ipywidgets panel)
  tests/               pytest files, one per src module
  notebooks/main.ipynb the single results notebook (sections per module)
  results/             CSV tables, PNG figures, best_params_m1.json, best_params_m2.json, best_params_m3.json

## 5. Metrics (src/metrics.py)
Ground-truth tumor mask T. Background ring B = dilate(T, disk(10)) minus T, excluding pixels where the ORIGINAL image is 0 (outside the head).
Before computing contrast-type metrics, rescale the image to [0, 1] using its 1st and 99th percentiles (clip), so that methods that change the dynamic range are compared fairly.
- psnr(ref, img): data_range = 1.
- ssim(ref, img): skimage structural_similarity, data_range = 1.
- tumor_contrast(img, mask): |mean(img[T]) - mean(img[B])|.
- cnr(img, mask): |mean(img[T]) - mean(img[B])| / std(img[B]).
- boundary_sharpness(img, mask): mean Sobel gradient magnitude over the contour pixels of T (T minus its 3x3 erosion).
- dice(pred, gt), iou(pred, gt).
- roi_box(mask, margin=20): bounding box of the GT mask expanded by margin pixels (Cheng-style augmented tumor region).
- roi_dice(img, mask, seg_fn): apply the segmentation function only inside roi_box, keep the largest connected component, then compute Dice against the GT. This isolates the effect of enhancement. Also report whole_slice_dice (segmentation on the full slice) as a secondary, expectedly lower, number.
- runtime: seconds per slice, measured with time.perf_counter, mean over test slices.

## 6. Module APIs (contract)
data.py
- load_dataset(root) -> list[dict] with keys id, pid, label, image, mask
- make_split(records, seed=42, ratios=(0.7, 0.15, 0.15)) -> dict {train: [ids], val: [ids], test: [ids]}
- add_noise(img, sigma, kind='gaussian', rng=None) -> img  (kind in 'gaussian', 'rician'; sigma on 0-255 scale)

m1_denoise.py
- denoise(img, method, **params) -> img
- methods: 'gaussian' (sigma), 'median' (ksize), 'bilateral' (sigma_color, sigma_space), 'anisotropic' (n_iter, kappa, gamma; Perona-Malik, implemented by us in numpy), 'nlm' (h, patch_size, patch_distance; skimage.restoration.denoise_nl_means)
- PARAM_GRIDS: dict method -> dict of lists, used for tuning

m2_contrast.py
- enhance(img, method, **params) -> img
- methods: 'stretch' (p_low, p_high), 'gamma' (gamma), 'he', 'clahe' (clip_limit, tile_grid), 'clahe_he' (CLAHE then HE), 'he_clahe' (HE then CLAHE)
- PARAM_GRIDS: dict

m3_morph.py
- enhance(img, method, **params) -> img
- methods: 'tophat' (se_radius; img + white_tophat - black_tophat, clipped to [0, 1]), 'multiscale_tophat' (radii list), 'gradient' (se_radius; morphological gradient added to the image with weight alpha)
- segment(img, method='otsu', **params) -> bool mask. methods: 'otsu', 'adaptive' (block_size, offset)
- clean_mask(mask, open_radius=2, close_radius=3, min_area=50) -> bool mask
- PARAM_GRIDS: dict

pipeline.py
- load_best_params(results_dir) -> dict
- run(img, cfg) -> dict with keys 'denoised', 'contrast', 'morph', 'mask'; cfg selects which stages are on (m1, m2, m3) and their params

unet.py
- build_unet(base=32) -> torch.nn.Module; train(train_ids, val_ids, input_kind='raw'|'enhanced', epochs, ...) -> model, history; predict(model, img) -> prob map

interface.py
- launch_panel(records, test_ids) -> displays the ipywidgets panel in the notebook

## 7. Evaluation protocol (all modules)
1. Tune on the val split with the PARAM_GRIDS. Primary selection metric: Module 1 = mean PSNR over the three sigma levels (Gaussian + Rician), Module 2 = mean CNR, Module 3 = mean roi_dice. Write the winner's params to results/best_params_mN.json.
2. Report on the TEST split only: mean +- std per method, overall and per tumor type; runtime per slice; paired Wilcoxon signed-rank test against the baseline (no processing for M2/M3, noisy image for M1).
3. Save: results/mN_test_metrics.csv, and figures: a 3-row grid (one slice per tumor type) with original and every method, plus histograms for M2.
4. Failure analysis: for each module save the 3 best and 3 worst test slices (largest metric gain / loss versus baseline) with the GT contour drawn, and write 4-6 sentences on why they fail (low-contrast tumors, tumors touching bright skull or vessels, noise amplification, over-smoothing). Base the explanation only on what is visible in the figures and numbers.
5. Full pipeline (pipeline.py): compare raw, +M1, +M1+M2, +M1+M2+M3 on the test split with roi_dice, whole_slice_dice, cnr, boundary_sharpness. Also stress test with sigma = 10 Gaussian noise added to the input.

## 8. U-Net (AI-based comparison)
- 2D U-Net, 4 down/up levels, base 32 channels, batch norm, input 1x256x256 (images downsampled from 512 with INTER_AREA, masks with INTER_NEAREST), output 1 channel, sigmoid.
- Loss = BCE + Dice loss. Adam, lr 1e-3, batch 16, up to 40 epochs, early stopping on val Dice (patience 8). Augmentation: horizontal flip, rotation within +-10 degrees. Seed 42.
- Train two models: input_kind='raw' and input_kind='enhanced' (output of pipeline M1+M2). Evaluate on the test split with Dice and IoU (predictions upsampled to 512 with nearest neighbour, threshold 0.5). Compare with the classical roi_dice and whole_slice_dice, and report training time and inference time.
- Save weights to results/unet_raw.pt and results/unet_enhanced.pt (git-ignored if large).

## 9. Interface (Module 4)
ipywidgets panel inside the notebook:
- Slice selector (test split ids, with tumor type shown).
- Per-module dropdown (method) and sliders for the method's parameters. Updates on slider release (continuous_update=False) because NLM is slow.
- Four views side by side: original, processed, difference image, histogram overlay. Checkbox to draw the ground-truth contour.
- Live metric table for the current slice: CNR, tumor_contrast, boundary_sharpness, SSIM versus original, roi_dice (if M3 is active).
- A button to save the current view as PNG in results/.

## 10. Definition of done
- pytest passes.
- notebooks/main.ipynb runs top to bottom on a clean environment (Colab) and regenerates every table and figure in results/.
- README explains setup, where to download the data, how to run the notebook, and cites the dataset.
- Every number or claim in the notebook text is traceable to a CSV or figure.
