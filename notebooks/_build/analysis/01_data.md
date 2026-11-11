**Dataset.** Figshare Brain Tumor Dataset by Jun Cheng: 3064 T1-weighted contrast-enhanced slices from 233 patients with three tumor types (708 meningioma, 1426 glioma, 930 pituitary tumor). Every slice comes with a manually traced tumor border and a binary tumor mask.

- Source: https://figshare.com/articles/dataset/brain_tumor_dataset/1512427, DOI [10.6084/m9.figshare.1512427](https://doi.org/10.6084/m9.figshare.1512427)
- License: CC BY 4.0
- Citation: J. Cheng, "Brain tumor dataset", Figshare, 2017, and J. Cheng et al., "Enhanced performance of brain tumor classification via tumor region augmentation and partition", PLoS ONE 10(10): e0140381, 2015.

**Loading (`src/data.py`).** The files are MATLAB v7.3 (HDF5) and are read with `h5py`. We checked the real files before writing the loader: each file holds a struct `cjdata` with the fields `label` (1 meningioma, 2 glioma, 3 pituitary), `PID`, `image` (int16), `tumorBorder` and `tumorMask`, exactly as documented. 3049 slices are 512×512 and 15 slices are 256×256; the small ones are resized to 512×512 (bilinear for the image, nearest neighbour for the mask). Each image is min-max normalised to [0, 1] and stored as float32. No slice has an empty mask.

**Split.** Patient-wise by `PID` with seed 42, 70% / 15% / 15% of the slices of every tumor type (each patient has a single tumor type in this dataset). The split is saved in `data/split.json` and committed, so every method uses the same test slices. The table is recomputed below.
