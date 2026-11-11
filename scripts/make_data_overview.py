"""Data overview: split table and results/data_overview.png (SPEC section 3, prompt 1 step 6).

Usage: python -m scripts.make_data_overview
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts import common as C
from scripts.prepare_split import summarize
from src import data, metrics as M


def split_table() -> pd.DataFrame:
    records = data.load_dataset(with_images=False)
    table = pd.DataFrame(summarize(records, data.load_split()))
    table.to_csv(C.RESULTS / "split_summary.csv", index=False)
    return table


def fig_overview():
    import matplotlib.pyplot as plt
    C.setup_style()
    examples = C.example_ids()
    recs = C.records_by_id(examples.values())
    fig, axes = plt.subplots(3, 3, figsize=(8.6, 8.8))
    for r, (name, sid) in enumerate(examples.items()):
        rec = recs[sid]
        img, mask = rec["image"], rec["mask"]
        ring = M.ring_mask(mask, img)
        r0, r1, c0, c1 = C.crop_box(mask)
        C.show(axes[r, 0], img, "slice with GT contour" if r == 0 else None)
        C.contour(axes[r, 0], mask, lw=1.0)
        C.show(axes[r, 1], img[r0:r1, c0:c1], "tumor crop: GT contour and ROI box" if r == 0 else None)
        C.contour(axes[r, 1], mask[r0:r1, c0:c1], lw=1.2)
        b0, b1, d0, d1 = M.roi_box(mask)
        axes[r, 1].add_patch(plt.Rectangle((d0 - c0 - 0.5, b0 - r0 - 0.5), d1 - d0, b1 - b0, fill=False,
                                           edgecolor=C.PRED_COLOR, linewidth=1.0, linestyle="--"))
        overlay = np.dstack([img[r0:r1, c0:c1]] * 3)
        tint = np.zeros_like(overlay)
        tint[..., 0], tint[..., 1], tint[..., 2] = 1.0, 0.69, 0.0   # ring in orange
        a = 0.55 * ring[r0:r1, c0:c1][..., None]
        C.show(axes[r, 2], overlay * (1 - a) + tint * a, "background ring B (orange)" if r == 0 else None)
        C.contour(axes[r, 2], mask[r0:r1, c0:c1], lw=1.2)
        axes[r, 0].set_ylabel(f"{name}\nslice {sid}, tumor {int(mask.sum())} px", fontsize=9)
    fig.suptitle("One test slice per tumor type: ground truth (cyan), ROI box (dashed, GT box + 20 px), ring B",
                 fontsize=10)
    fig.tight_layout()
    return C.save_fig(fig, "data_overview.png")


if __name__ == "__main__":
    print(split_table().to_string(index=False))
    print("wrote", fig_overview())
