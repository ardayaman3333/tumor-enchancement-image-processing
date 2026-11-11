"""Train the U-Net from scratch (SPEC section 8). Colab-friendly: one command, GPU if available.

Usage:
    python -m scripts.train_unet                      # both models: raw and enhanced
    python -m scripts.train_unet --kind raw --epochs 40

Writes results/unet_<kind>.pt (weights with the best val Dice) and results/unet_history_<kind>.csv.
The 'enhanced' model takes the classical pipeline output of M1 + M2 (tuned parameters from
results/best_params_m1.json and best_params_m2.json) as its input.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import data, unet  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", nargs="+", default=list(unet.INPUT_KINDS), choices=unet.INPUT_KINDS)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--workers", type=int, default=max(1, min((os.cpu_count() or 2) - 2, 16)),
                    help="processes used only to prepare the 256x256 arrays")
    args = ap.parse_args(argv)

    split = data.load_split()
    device = unet.pick_device()
    print(f"device: {device}; train {len(split['train'])} slices, val {len(split['val'])} slices", flush=True)
    for kind in args.kind:
        model, history = unet.train(split["train"], split["val"], input_kind=kind, epochs=args.epochs,
                                    batch_size=args.batch_size, lr=args.lr, patience=args.patience,
                                    workers=args.workers)
        best = max(history, key=lambda h: h["val_dice"])
        print(f"[unet {kind}] done: {len(history)} epochs, best val Dice {best['val_dice']:.4f} at epoch "
              f"{best['epoch']}, training time {history[-1]['train_seconds_total']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
