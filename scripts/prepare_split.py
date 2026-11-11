"""Create data/split.json: patient-wise 70/15/15 split with seed 42 (SPEC section 3).

Usage: python scripts/prepare_split.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import data  # noqa: E402


def summarize(records, split) -> list[dict]:
    """One row per split: number of slices, patients and slices per tumor type."""
    by_id = {r["id"]: r for r in records}
    rows = []
    for name in ("train", "val", "test"):
        recs = [by_id[i] for i in split[name]]
        counts = Counter(r["label"] for r in recs)
        rows.append({
            "split": name,
            "slices": len(recs),
            "patients": len({r["pid"] for r in recs}),
            **{data.LABEL_NAMES[k]: counts.get(k, 0) for k in (1, 2, 3)},
        })
    return rows


def main() -> None:
    records = data.load_dataset(data.DEFAULT_RAW, with_images=False)
    split = data.make_split(records, seed=data.SEED)
    data.assert_no_pid_overlap(records, split)
    data.save_split(split)
    print(f"wrote {data.DEFAULT_SPLIT}")
    print(f"{'split':<6}{'slices':>8}{'patients':>10}{'meningioma':>12}{'glioma':>8}{'pituitary':>11}")
    for row in summarize(records, split):
        print(f"{row['split']:<6}{row['slices']:>8}{row['patients']:>10}"
              f"{row['meningioma']:>12}{row['glioma']:>8}{row['pituitary']:>11}")
    total = sum(len(v) for v in split.values())
    print(f"total slices: {total}; share: " + ", ".join(f"{k} {len(v) / total:.3f}" for k, v in split.items()))


if __name__ == "__main__":
    main()
