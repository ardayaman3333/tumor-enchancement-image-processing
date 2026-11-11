**How this notebook is organised.** The code of every method is in `src/` and the experiment code (grid search, test evaluation, figures) is in `scripts/`. Each section below calls that code and shows its tables and figures.

- With `RERUN_EXPENSIVE = False` (default) the notebook loads the tables saved in `results/` and, when the dataset is available, redraws every figure from the data and the tuned parameters. This takes a few minutes.
- With `RERUN_EXPENSIVE = True` every grid search, every test evaluation and both U-Net trainings are repeated from scratch and all files in `results/` are regenerated.
- Random seed 42 is used everywhere (split, synthetic noise, network initialisation and augmentation).
- No test leakage: parameters are tuned on the val split only, and every number reported as a result comes from the test split.
