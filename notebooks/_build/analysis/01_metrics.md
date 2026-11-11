The figure shows one test slice per tumor type. These three slices are used in every 3-row figure of this notebook. They were chosen without looking at any method output: for each type it is the test slice whose tumor area is the median of that type.

**Metrics (`src/metrics.py`).** `T` is the ground-truth tumor mask. The background ring `B` is `dilate(T, disk(10))` minus `T`, without the pixels where the original image is 0 (outside the head); it is drawn in orange above.

| Metric | Definition | Used for |
|---|---|---|
| PSNR | 10·log10(1 / MSE) against the clean image, data range 1 | Module 1 |
| SSIM | structural similarity (Wang et al. 2004), data range 1 | Modules 1, 2 |
| Tumor contrast | \|mean(T) − mean(B)\| | Modules 2, 3 |
| CNR | \|mean(T) − mean(B)\| / std(B) | all |
| Boundary sharpness | mean Sobel gradient magnitude on the contour of T (T minus its 3×3 erosion) | all |
| Dice, IoU | overlap of a predicted mask with T | Module 3, pipeline, U-Net |
| ROI Dice | threshold only inside the GT bounding box + 20 px, keep the largest connected component, then Dice | Module 3, pipeline |
| Whole-slice Dice | same threshold on the full slice, largest component, Dice | Module 3, pipeline, U-Net |
| Runtime | seconds per slice with `time.perf_counter`, mean over the test slices | all |

Two rules matter when reading the numbers:

1. **Percentile rescaling.** Before tumor contrast, CNR and boundary sharpness are computed, the image is clipped to its 1st and 99th percentiles and rescaled to [0, 1]. A method therefore cannot win only by changing the dynamic range. A consequence is that pure linear stretching between the 1st and 99th percentiles leaves these three metrics unchanged by construction.
2. **ROI Dice is a semi-supervised measure.** The ground-truth box tells the threshold where the tumor is. ROI Dice measures how separable the tumor is from its surroundings after enhancement; it is not a detection result. The whole-slice Dice uses no ground-truth information and is reported next to it.
