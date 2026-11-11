*Owner: Deniz Değirmenci. Code: `src/m3_morph.py`, `scripts/run_m3.py`, tests: `tests/test_m3.py`.*

**Enhancement methods.** `enhance(img, method, **params)`, all with disk-shaped structuring elements:

- **Top-hat** (`se_radius`): the white top-hat (image minus its opening) keeps bright structures smaller than the structuring element, the black top-hat (closing minus image) keeps dark ones. The enhanced image is `img + white_tophat − black_tophat`, clipped to [0, 1]: small bright details get brighter and small dark details darker (Hassanpour et al. 2015).
- **Multi-scale top-hat** (`radii`): the white and black top-hats are computed for several radii and averaged, so small structures are enhanced fully and larger ones in proportion to the number of scales that contain them. (We first used the maximum over the scales; that gives the same image as the largest radius alone, so we replaced it by the mean.)
- **Morphological gradient** (`se_radius`, `alpha`): dilation minus erosion is large on edges; it is added to the image with weight `alpha`, which brightens boundaries.

**Segmentation.** `segment(img, 'otsu')` uses the global threshold that maximises the between-class variance (Otsu 1979); `segment(img, 'adaptive', block_size, offset)` compares each pixel with a Gaussian-weighted local mean. Bright pixels are foreground. `clean_mask` applies an opening (radius 2), a closing (radius 3) and removes components smaller than 50 pixels.

**Why an ROI box.** A global threshold on a whole brain slice returns skull, fat and vessels, not the tumor, whatever the enhancement. To measure what enhancement does to the *separability of the tumor from its surroundings*, the threshold is applied only inside the ground-truth bounding box expanded by 20 px (the "augmented tumor region" idea of Cheng et al. 2015) and the largest connected component is kept. **This is a semi-supervised evaluation: the box comes from the ground truth.** It is a change from the interim plan, where Dice/IoU were described as the overlap of an Otsu mask without mentioning a box. The whole-slice Dice (same threshold on the full slice, largest component, no ground-truth information) is reported honestly next to it and is expected to be much lower.

**Tuning protocol.** Five variants are compared: `none+otsu` (baseline), `none+adaptive`, and `tophat`, `multiscale_tophat`, `gradient` followed by Otsu. For every parameter combination (48 in total) the mean ROI Dice on all 449 val slices is computed and the best setting per variant is kept.

**Test protocol.** ROI Dice, ROI IoU, whole-slice Dice, CNR, boundary sharpness and runtime (enhancement of the full slice plus thresholding in the box) on the test split.
