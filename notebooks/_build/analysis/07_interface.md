*Owner: Arda Yaman. Code: `src/interface.py`, tests: `tests/test_interface.py`.*

`interface.launch_panel(records, test_ids)` shows an ipywidgets panel in which every method of Modules 1–3 can be tried on any test slice. The logic is separated from the widgets: `interface.render(record, cfg)` is a pure function that returns the images and the metrics, and it is tested without a notebook.

**Controls**

| Control | What it does |
|---|---|
| Slice | selects a test slice; the tumor type is shown next to the id |
| Module 1 / 2 / 3 checkbox | switches the stage on or off (the stages are chained M1 → M2 → M3) |
| method | the method of that module; the sliders below it change with the method |
| parameter sliders | names and ranges are read from each module's `PARAM_GRIDS`, so the panel stays in sync with the code; the start values are the tuned parameters from `results/` |
| Draw GT contour | draws the ground-truth tumor contour (cyan) on the three image views |
| Draw predicted mask (M3) | draws the Otsu-in-ROI mask (orange) on the processed view when Module 3 is on |
| Save view as PNG | writes the current four views to `results/panel_slice<id>_<methods>.png` |

**Views.** Original, processed, difference image (processed − original; red = brighter, blue = darker) and the two histograms (pixels inside the head).

**Live metrics.** CNR, tumor contrast, boundary sharpness and SSIM against the original for the current slice, each for the original and the processed image, plus ROI Dice when Module 3 is on.

**Responsiveness.** The panel updates when a slider is released (`continuous_update=False`). The current slice and the Module 1 output are cached, so changing a Module 2 or 3 slider does not repeat the denoising; the status line shows how long the last update took.

The panel needs a live kernel. The three screenshots below were saved with the same code (`scripts/make_panel_examples.py`) for readers of a static copy of this notebook.
