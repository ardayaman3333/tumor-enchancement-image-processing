### Limitations

- **One dataset, 2D slices.** All 3064 slices come from a single public dataset; we did not test on data from another source or scanner, so we cannot say how well the tuned parameters generalise. Slices are processed independently, without the 3D context.
- **One MR sequence.** Only T1-weighted contrast-enhanced images. Tumor appearance in T2 or FLAIR is different, so the tuned parameters do not transfer automatically.
- **ROI-based evaluation.** ROI Dice uses the ground-truth bounding box. It measures separability, not detection, and it cannot be used on a new slice without a mask. The whole-slice numbers show that the classical pipeline does not locate the tumor by itself.
- **Bright-foreground threshold.** Otsu and the adaptive threshold label bright pixels as tumor. `results/dataset_stats.csv` shows that only half of the glioma test slices have a tumor brighter than its ring, so this assumption is wrong for the other half.
- **Synthetic noise.** Module 1 is evaluated on noise we added. The original slices already contain acquisition noise that we cannot measure, and real MR noise is spatially varying (Manjón et al. 2010).
- **Metric choice.** The tuned parameters depend on the selection metric (PSNR, CNR, ROI Dice). A metric measures one aspect of visibility; none of them is a reading study.
- **No clinical validation.** No radiologist rated the enhanced images. Nothing here should be used for diagnosis.
- **Slices of one patient are correlated.** The split is patient-wise, but the Wilcoxon tests treat the 470 test slices as independent pairs, so the p-values are optimistic.

### What we would do next

- Replace the ground-truth box by a detected box (for example the bounding box of the U-Net prediction) and use the classical enhancement inside it, so that the pipeline works without a mask.
- Make the threshold polarity-aware (tumor darker or brighter than its surroundings) for gliomas.
- Estimate the noise level per slice and choose the denoising strength from it, instead of one global setting.
- Evaluate on a second dataset (for example the LGG MRI segmentation dataset named as backup in our plan) and add a small reader study.

### Team contributions

| Name | Module | Files | Notebook section | Outputs |
|---|---|---|---|---|
| Emir Mehmet Kavalcı | Module 1: noise reduction | `src/m1_denoise.py`, `scripts/run_m1.py`, `tests/test_m1.py` | 2 | `results/m1_*.csv`, `best_params_m1.json`, `m1_grid.png`, `m1_bars.png`, `m1_failures.png` |
| Oğuz Ülgen | Module 2: contrast and histogram | `src/m2_contrast.py`, `scripts/run_m2.py`, `tests/test_m2.py` | 3 | `results/m2_*.csv`, `best_params_m2.json`, `m2_grid.png`, `m2_histograms.png`, `m2_bars.png`, `m2_failures.png` |
| Deniz Değirmenci | Module 3: morphology and thresholding | `src/m3_morph.py`, `scripts/run_m3.py`, `tests/test_m3.py` | 4 | `results/m3_*.csv`, `best_params_m3.json`, `m3_grid.png`, `m3_bars.png`, `m3_failures.png` |
| Arda Yaman | Module 4: interface; shared test set and metrics; pipeline and U-Net coordination | `src/interface.py`, `src/data.py`, `src/metrics.py`, `src/pipeline.py`, `src/unet.py`, `scripts/` (split, pipeline, U-Net, panel), matching tests | 0, 1, 5, 6, 7, 8 | `data/split.json`, `results/data_overview.png`, `pipeline_*.csv/png`, `unet_*.csv/png`, `panel_example_*.png`, README |

### References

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
