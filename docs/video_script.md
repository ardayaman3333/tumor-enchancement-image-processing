# Video script (hard limit 10:00)

Enhancement of Tumor Regions in Brain MRI. Five presenters, one video. All numbers are from `results/*.csv` (test split, 470 slices), except Module 1, which presents Emir's independent study (`contrib/m1_emir/`); the source file is given for every slide.

Speaking rate: about 130 words per minute. The time budget below adds up to **582 seconds (9:42)**, which leaves 18 seconds for transitions before the 10:00 limit. The word counts exclude the sentences marked *(optional)*.

| # | Section (instructor's flow) | Presenter | Seconds | Words in the script |
|---|---|---|---|---|
| 1 | Problem and motivation | Arda Yaman | 48 | 105 |
| 2 | Data | Arda Yaman | 52 | 111 |
| 3 | Methods and results, Module 1 | Emir Mehmet Kavalcı | 88 | 194 |
| 4 | Methods and results, Module 2 | Oğuz Ülgen | 88 | 195 |
| 5 | Methods and results, Module 3 | Deniz Değirmenci | 88 | 180 |
| 6 | Comparison: pipeline and the AI-based method | Arda Yaman | 73 | 157 |
| 7 | Interface demo | Arda Yaman | 42 | 89 |
| 8 | Failure cases, limitations, changes from the plan | Emirhan Çolakoğlu | 40 | 84 |
| 9 | Member contributions | Arda Yaman | 27 | 61 |
| 10 | Conclusion | Arda Yaman | 36 | 79 |
| | **Total** | | **582** | 1255 |

Every presenter should rehearse their part aloud with a timer. The sentences marked *(optional)* are not in the budget: read them only if the rehearsal shows spare time.

---

## 1. Problem and motivation (Arda, 48 s)

**Show:** slide 1 (title) for the greeting and names; slide 2 from "Picture a brain scan...".

> Hello everyone, and thank you for watching. We are Arda, Emir, Oğuz, Deniz and Emirhan. Picture a brain scan where the tumor almost disappears into the tissue around it, because of noise, low contrast and weak boundaries. That is the problem we worked on: can classical image processing make the tumor stand out, and can we prove it with numbers? Our input is a single MRI slice. Our output is a cleaner, higher-contrast slice, a candidate tumor mask, and an interactive panel to compare methods. And we never judge by eye: every method is measured against the expert's tumor mask, on the same test slices.

## 2. Data (Arda, 52 s)

**Show:** slide 3 for the whole section.

> We use the Figshare brain tumor dataset by Jun Cheng, licensed CC BY 4.0. It has 3064 T1-weighted contrast-enhanced slices from 233 patients, with meningioma, glioma and pituitary tumors, and a hand-drawn mask for every slice. We split by patient, so no patient is in two sets: 2145 slices for training, 449 for validation and 470 for testing. Parameters are tuned on validation only. All results you will see are from the test set. Our tumor metrics compare the tumor with a ten-pixel ring around it, shown here in orange. One fact matters later: every meningioma and pituitary tumor is brighter than its ring, but only half of the gliomas are.

## 3. Module 1, noise reduction (Emir, 88 s)

**Show:** slide 4; slide 5 from "Every filter helps clearly."; slide 6 from "The gain is smallest...". Numbers are from Emir's study (`contrib/m1_emir/outputs/module1/*.csv`, 150 test slices of his own patient-wise split), not from `results/`.

> My module is noise reduction. I compared five filters: Gaussian, median, bilateral, Perona-Malik anisotropic diffusion, which I implemented in NumPy, and non-local means. A real slice has no noise-free version, so I used the original as the reference, added Gaussian and Rician noise at three levels, and measured PSNR and SSIM, also inside the tumor region. I tuned on 30 slices and tested on 150 slices from other patients.
>
> Every filter helps clearly. For Rician noise at sigma 0.05 the noisy image has 25.2 decibels, and the filters reach 27.7 to 28.5. Inside the tumor region the SSIM rises from 0.64 to about 0.9. My selection rule, fixed before testing, was the best average SSIM rank under Rician noise, the realistic MRI noise. Non-local means wins, and it also has the highest PSNR in five of the six conditions. Its cost is speed: 0.57 seconds per slice, against 5 milliseconds for the bilateral filter.
>
> The gain is smallest on small, high-contrast tumors, mostly pituitary tumors, where the clean image is already easy.
>
> In the shared pipeline we use the bilateral filter: it is only 0.2 decibels below non-local means and about 100 times faster.

**Questions the instructor might ask (Emir)**

1. *Why non-local means and not the median filter, which has a higher SSIM under Gaussian noise?* MRI magnitude noise is Rician, not Gaussian, so the rule (fixed before looking at the test results) was the best mean SSIM rank over the three Rician levels. NLM ranks 2nd, 1st and 3rd (mean rank 2.0), ahead of Gaussian (2.3) and bilateral (2.7). At Rician σ = 0.05 it has both the highest PSNR (28.52 dB) and the highest SSIM (0.687). Over all six conditions NLM has the highest PSNR in five; the median filter wins only at Rician σ = 0.1 (22.19 against 21.96 dB) (`table_all_conditions.csv`).
2. *Why are your numbers different from notebook section 2 (32.9 dB)?* Different setup: my own split of 150 test slices, noise σ of 0.02, 0.05 and 0.1 instead of 5, 10 and 20 on the 0–255 scale, one tuned setting per noise level instead of one per method, and percentile normalisation. The conclusions agree: the five filters are close, bilateral and NLM are on top, NLM is much slower.
3. *How does the filter know the noise level of a real slice?* `estimate_sigma` (Immerkær, 1996) convolves the image with a Laplacian-difference kernel that removes smooth structure and measures what remains. `denoise()` then uses the parameters tuned for the closest estimated noise level.

## 4. Module 2, contrast and histogram (Oğuz, 88 s)

**Show:** slide 7; slide 8 from "The result surprised us."; slide 9 from "The effect depends on the tumor."

> My module is contrast enhancement. I compared linear stretching, gamma correction, global histogram equalization, CLAHE, and the two hybrids CLAHE then HE and HE then CLAHE. The selection metric is the contrast-to-noise ratio between the tumor and the ring around it.
>
> The result surprised us. Only gamma correction with gamma 1.5 raises the CNR, from 1.45 to 1.59. CLAHE leaves it unchanged, and global HE and the hybrids lower it to about 1.3. The reason is visible in the numbers: HE then CLAHE raises the tumor contrast from 0.17 to 0.27, but it raises the texture in the ring by 63 percent. Contrast goes up, noise goes up more.
>
> Global HE also changes the image most: its SSIM against the original is 0.43, because one mapping for the whole slice is dominated by the dark background.
>
> The effect depends on the tumor. Gamma improves 79 percent of the bright tumors but only 32 percent of the dark ones. HE and CLAHE do the opposite. The worst cases of gamma are gliomas with a dark center.
>
> A paper on this dataset reported that a CLAHE-HE hybrid was best for segmentation. With CNR we cannot confirm this. *(optional)* With a threshold-based Dice the hybrid has the highest mean, but the difference is not significant.

**Questions the instructor might ask (Oğuz)**

1. *Why does CLAHE not improve the CNR if it is designed to enhance local contrast?* CNR is contrast divided by the standard deviation in the ring. CLAHE raises contrast (0.172 → 0.209) and the ring standard deviation (0.125 → 0.151, +21%) by a similar factor. The best CLAHE setting by CNR was the weakest in our grid (clip limit 1).
2. *Why is linear stretching identical to the original in your table?* Our contrast metrics first rescale every image between its 1st and 99th percentiles, so that a method cannot win only by changing the dynamic range. A percentile stretch is then neutral by construction (CNR 1.445 → 1.445).
3. *What is the difference between HE and CLAHE?* HE uses one mapping from the cumulative histogram of the whole image. CLAHE computes the mapping per tile, clips the tile histogram at the clip limit to limit noise amplification, and blends neighbouring tiles bilinearly.

## 5. Module 3, morphology and thresholding (Deniz, 88 s)

**Show:** slide 10; slide 11 from "The honest result is negative."; slide 12 from "The main factor is polarity."

> My module is morphological enhancement and thresholding. The top-hat transform keeps structures smaller than a disk: we add the bright ones and subtract the dark ones. The morphological gradient, dilation minus erosion, highlights edges. After enhancement I apply Otsu thresholding and clean the mask.
>
> A threshold on a whole brain slice returns the skull, not the tumor: the whole-slice Dice is 0.07. So I apply the threshold only inside the ground-truth bounding box plus 20 pixels. This measures how separable the tumor is. It is a semi-supervised evaluation, because the box comes from the ground truth.
>
> The honest result is negative. Otsu on the original image gives a Dice of 0.51. After the gradient it is 0.48, after top-hat 0.48, and multi-scale top-hat 0.46. Top-hat does raise boundary sharpness, from 0.42 to 0.67, but it brightens every small bright structure, not only the tumor. Only the adaptive threshold is better, at 0.54.
>
> The main factor is polarity. For tumors brighter than their surroundings the Dice is 0.63. For darker tumors it is 0.13, because the threshold assumes a bright tumor. *(optional)* The worst cases are slices where the box touches the skull: the gradient brightens the skull edge, and Otsu selects the skull.

**Questions the instructor might ask (Deniz)**

1. *Is the ROI evaluation not cheating?* It would be if we called it detection. We report it as a measure of separability and say that the box comes from the ground truth. The number without the box is reported next to it (0.073) and is used for the comparison with the U-Net.
2. *Why did top-hat fail although the literature recommends it?* It enhances structures smaller than the structuring element. With radius 25 that includes vessels, gyri and the skull rim, so the CNR drops (1.445 → 1.322) while sharpness rises. The median tumor is about 63 px across, so large tumors are not lifted as a whole.
3. *How does Otsu choose the threshold?* It tries every gray level and keeps the one that maximises the variance between the two classes. It assumes two classes; in a box with tumor, tissue and skull there are three, and the brightest one wins.

## 6. Comparison: pipeline and the AI-based method (Arda, 73 s)

**Show:** slide 13; slide 14 from "As an AI-based comparison..."; slide 15 from "Without any box...".

> We chained the best method of each module: bilateral filter, gamma, gradient. Denoising alone raises the box Dice slightly, from 0.51 to 0.53. Adding gamma gives the best CNR, 1.68, but the Dice falls to 0.50, and with the gradient to 0.47. So the stages tuned separately do not add up.
>
> As an AI-based comparison we trained a U-Net from scratch on our training split, with no pretrained weights. The encoder compresses the image in four levels, the decoder restores the resolution, and skip connections bring back the fine detail. The loss is cross-entropy plus Dice.
>
> Without any box the U-Net reaches a Dice of 0.72, against 0.07 for the classical threshold. It is even better than the classical result with the box. We also trained it on the enhanced images: 0.72 again, the difference is not significant. The classical pipeline is faster on a CPU, 18 milliseconds against about 300, and every step can be explained.

## 7. Interface demo (Arda, 42 s)

**Show:** slide 16, or instead a screen recording of the live panel in `notebooks/main.ipynb` (section 7): pick a slice, switch Module 2 from gamma to CLAHE, move the clip limit slider, toggle the contours, press save.

> This is Module 4, the comparison panel. I choose a test slice and a method for each module. The sliders come from the parameter grids in the code. On the left is the original, then the processed image, the difference, and both histograms. The cyan line is the ground truth, the orange line is the predicted mask. When I switch from gamma to CLAHE and raise the clip limit, the table updates at once: here the contrast rises and the CNR falls, which is exactly the Module 2 result.

## 8. Failure cases, limitations, changes from the plan (Emirhan, 40 s)

**Show:** slide 17; slide 18 from "Compared with our interim plan...".

> Most failures have one cause: the methods assume a bright tumor, and half of the gliomas are dark. Our limits: one dataset, 2D slices, one MR sequence, synthetic noise, and no clinical validation. Compared with our interim plan there are two major changes. First, Dice is computed inside the ground-truth box, because a global threshold cannot show any difference between methods. Second, the AI-based method, left open in the plan, became a U-Net for segmentation. Fifteen slices were 256 by 256 and were resized.

**Questions the instructor might ask (Emirhan)**

1. *Why do the classical methods fail on dark gliomas?* Otsu, the adaptive threshold and gamma all assume that the tumor is brighter than its surroundings. Every meningioma and pituitary tumor is, but only half of the gliomas are. In Module 3 the box Dice is 0.63 for bright tumors and 0.13 for dark ones.
2. *Is computing Dice inside the ground-truth box not cheating?* It would be if we called it detection. On the whole slice the threshold finds the skull (Dice 0.07), so no method could be compared. Inside the box the number measures how separable the tumor is, and we say that the box comes from the ground truth. The fair comparison with the U-Net uses the whole slice: 0.073 against 0.717.
3. *What would you do next?* Replace the ground-truth box by the bounding box of the U-Net prediction, make the threshold work for dark tumors too, choose the denoising strength from the estimated noise of each slice, and test on a second dataset (notebook section 8, "What we would do next").

## 9. Member contributions (Arda, 27 s)

**Show:** slide 19 (the contribution table below).

> Emir did Module 1, noise reduction. Oğuz did Module 2, contrast. Deniz did Module 3, morphology and thresholding. I did the interface, the shared test set and metrics, the pipeline and the U-Net. Emirhan, who joined us later, presented the failure cases and limitations and edited the video. Each module has a notebook section, a source file, tests and result files.

| Name | Assigned task | Outputs |
|---|---|---|
| Emir Mehmet Kavalcı | Module 1: noise reduction | `contrib/m1_emir/` (code, notebook, outputs), `src/m1_denoise.py`, notebook section 2, `results/m1_*` |
| Oğuz Ülgen | Module 2: contrast and histogram | `src/m2_contrast.py`, notebook section 3, `results/m2_*` |
| Deniz Değirmenci | Module 3: morphology and thresholding | `src/m3_morph.py`, notebook section 4, `results/m3_*` |
| Arda Yaman | Module 4: interface; shared split and metrics; pipeline; U-Net | `src/interface.py`, `src/data.py`, `src/metrics.py`, `src/pipeline.py`, `src/unet.py`, notebook sections 0, 1, 5 to 8, `results/pipeline_*`, `results/unet_*`, README |
| Emirhan Çolakoğlu | Failure cases, limitations and changes from the plan (presentation); video editing | Slides 17–18, final video |

## 10. Conclusion (Arda, 36 s)

**Show:** slide 20.

> So, what did we learn? Denoising is cheap and always helps. Contrast methods raise contrast, but only gamma raises the contrast-to-noise ratio. Morphology sharpens edges, but it does not help a threshold. The U-Net is far better at finding the tumor, while the classical steps are faster and easy to explain, so the best answer is to use both. Our biggest lesson: a method that looks better is not always better once you measure it. Thank you for listening!

**Questions the instructor might ask (Arda)**

1. *Is the comparison between the classical pipeline and the U-Net fair?* Only when the same information is used. The classical ROI Dice (0.527 at best) uses the ground-truth box, the U-Net does not. The fair pair is whole-slice Dice 0.073 against U-Net Dice 0.717. We state this in the notebook.
2. *Did you just run a ready-made model?* No. The network is defined in `src/unet.py` (4 levels, 32 base channels, 7.8 million parameters) and trained from scratch with seed 42 on our 2145 training slices; training took 631 s for the raw model, with early stopping at epoch 31 and the best weights from epoch 23.
3. *Why does classical enhancement not help the U-Net?* The difference is +0.001 Dice (p = 0.26). A convolutional network can learn smoothing and an intensity curve itself. The enhanced model produces more good masks (68.9% against 65.3% with Dice ≥ 0.7) and more complete misses (8.9% against 5.7% with Dice < 0.1), which is the same polarity effect of gamma as in the classical pipeline.

---

## Numbers that are not in `results/` (fill in before recording)

- **Presentation and upload date**: the video must be uploaded by 16 December 2026.
- Nothing else is missing: every result quoted above is in `results/*.csv`.
