"""Check that the numbers quoted in the notebook text and the README exist in results/.

Usage: python -m scripts.check_numbers

Every decimal number in the markdown cells of notebooks/main.ipynb and in README.md is looked up
in the summary CSV and JSON files of results/ (per-slice files are skipped; as is, as a percentage, in milliseconds, or as a rounded
p-value mantissa). Numbers that cannot be found are listed for manual review; a few are expected
(parameter values, citations, derived quantities that the text explains).
"""
from __future__ import annotations

import json
import re

import nbformat
import numpy as np
import pandas as pd

from scripts import common as C

# values that are parameters, definitions or bibliographic numbers, not results
ALLOWED = {
    "0.25", "0.2", "0.5", "1.5", "0.7", "0.1", "0.05", "0.01", "4.0", "10.6084", "10.1371", "3.10",
    "7.3", "1.0", "0.0", "0.00", "0.001",
}


def result_values() -> set[str]:
    values: list[float] = []
    for path in C.RESULTS.glob("*.csv"):
        if path.name.endswith("_per_slice.csv"):   # thousands of values: would match anything
            continue
        df = pd.read_csv(path)
        values.extend(df.select_dtypes("number").to_numpy(dtype=float).ravel().tolist())
    for path in C.RESULTS.glob("*.json"):
        def walk(obj):
            if isinstance(obj, dict):
                for v in obj.values():
                    walk(v)
            elif isinstance(obj, list):
                for v in obj:
                    walk(v)
            elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
                values.append(float(obj))
        walk(json.loads(path.read_text()))
    arr = np.array([v for v in values if np.isfinite(v)])
    out: set[str] = set()
    for scale in (1.0, 100.0, 1000.0):          # as is, percent, milliseconds
        for digits in (0, 1, 2, 3):
            out.update(f"{v:.{digits}f}" for v in np.abs(arr * scale))
    for v in arr[(arr > 0) & (arr < 0.05)]:     # p-values written as mantissa x 10^-k
        mant = v / 10 ** np.floor(np.log10(v))
        out.update({f"{mant:.0f}", f"{mant:.1f}"})
    return out


def text_sources() -> dict[str, str]:
    nb = nbformat.read(C.REPO / "notebooks" / "main.ipynb", as_version=4)
    texts = {f"notebook cell {i}": c.source for i, c in enumerate(nb.cells) if c.cell_type == "markdown"}
    texts["README.md"] = (C.REPO / "README.md").read_text(encoding="utf-8")
    return texts


def main() -> int:
    known = result_values()
    missing = []
    total = 0
    for name, text in text_sources().items():
        text = re.sub(r"`[^`]*`", " ", text)                    # code spans (file names, parameters)
        text = re.sub(r"https?://\S+|doi:\s*\S+", " ", text)
        for m in re.finditer(r"(?<![\w.])\d+\.\d+(?![\w])", text):
            token = m.group(0)
            total += 1
            if token in known or token in ALLOWED:
                continue
            start = max(0, m.start() - 60)
            missing.append((name, token, text[start:m.end() + 30].replace("\n", " ")))
    print(f"{total} decimal numbers checked, {len(missing)} not found in results/")
    for name, token, context in missing:
        print(f"  {name}: {token}   ...{context}...")
    return len(missing)


if __name__ == "__main__":
    main()
