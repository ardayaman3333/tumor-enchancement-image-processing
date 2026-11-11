*Owner: Arda Yaman (coordination). Code: `src/unet.py`, `scripts/train_unet.py`, `scripts/run_unet.py`, tests: `tests/test_unet.py`.*

**Why a U-Net.** The classical pipeline can make the tumor more separable, but it cannot *find* the tumor in a whole slice. A segmentation network learns where tumors are from the training masks. We compare the two on the same test slices. No pretrained model is used: the network is defined in `src/unet.py` and trained from scratch on our training split.

**How the U-Net works** (Ronneberger et al. 2015).

- **Encoder.** Four levels. Each level applies two 3×3 convolutions (each followed by batch normalisation and ReLU) and then a 2×2 max-pooling that halves the resolution. The number of channels doubles at every level: 32, 64, 128, 256. The encoder turns the image into coarse feature maps that describe *what* is in the image over a large receptive field.
- **Bottleneck.** Two more convolutions with 512 channels at 16×16.
- **Decoder.** Four levels. Each level doubles the resolution with a 2×2 transposed convolution, concatenates the encoder feature map of the same resolution (**skip connection**) and applies two 3×3 convolutions. The skip connections bring back the fine spatial detail that pooling removed, so the output mask has sharp borders.
- **Output.** A 1×1 convolution gives one value per pixel; a sigmoid turns it into a tumor probability. (In the code the network returns the value before the sigmoid and the sigmoid is applied inside the loss and in `predict`, which is numerically more stable and is the same model.)
- **Loss.** Binary cross-entropy plus soft Dice loss. Cross-entropy gives a smooth per-pixel signal; the Dice term directly rewards overlap and compensates for the class imbalance (the tumor covers 1.7% of a slice on average, `results/dataset_stats.csv`).

**Training setup (SPEC section 8).** Input 1×256×256 (slices downsampled from 512 with area interpolation, masks with nearest neighbour). Adam, learning rate 1e-3, batch size 16, at most 40 epochs, early stopping when the val Dice has not improved for 8 epochs; the weights of the best val epoch are kept. Augmentation: horizontal flip (p = 0.5) and a random rotation within ±10°. Seed 42. Mixed precision on the GPU.

**Two models.**

- `raw`: the input is the original slice.
- `enhanced`: the input is the output of the classical pipeline M1 + M2 with the tuned parameters. This tests whether classical enhancement helps the network.

**Evaluation.** The probability map is upsampled to 512×512 with nearest neighbour and thresholded at 0.5; Dice and IoU are computed against the 512×512 ground truth of every test slice. Inference time is measured per slice with `predict` on the CPU and on the GPU; for the `enhanced` model the time of the classical preprocessing is added.
