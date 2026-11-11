# Enhancement of Tumor Regions in Brain MRI

**Image Processing project, topic 1: Enhancement of Tumor Regions in Medical Images**

Team: Arda Yaman, Emir Mehmet Kavalcı, Oğuz Ülgen, Deniz Değirmenci

**Problem.** In T1-weighted contrast-enhanced brain MRI slices the tumor is often hard to separate from the surrounding tissue because of noise, low contrast and weak boundaries. We make the tumor region more visible with classical image processing and measure the effect with the expert tumor masks of the dataset.

- **Input:** a 2D grayscale brain MRI slice (512×512, float in [0, 1]) containing a meningioma, a glioma or a pituitary tumor.
- **Output:** a denoised and contrast-enhanced slice, a boundary-enhanced slice with a candidate tumor mask, and an interactive panel that shows original and processed images side by side.
- **Evaluation:** all methods are compared on the same patient-wise test split with PSNR and SSIM (denoising, synthetic noise), tumor-to-ring contrast, CNR and boundary sharpness (enhancement), Dice and IoU of a fixed thresholding step against the ground-truth mask (segmentation), and runtime per slice. A U-Net trained by us from scratch is the AI-based comparison.

| Section | Content |
|---|---|
| 1 | Data and patient-wise split, metrics |
| 2 | Module 1: noise reduction (Gaussian, median, bilateral, Perona-Malik, non-local means) |
| 3 | Module 2: contrast and histogram methods (stretching, gamma, HE, CLAHE, hybrids) |
| 4 | Module 3: morphology and thresholding (top-hat, multi-scale top-hat, gradient, Otsu, adaptive) |
| 5 | Full pipeline M1 → M2 → M3 and ablation |
| 6 | U-Net comparison |
| 7 | Module 4: interactive comparison panel |
| 8 | Conclusions, limitations, team contributions, references |
