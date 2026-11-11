"""AI-based comparison: a 2D U-Net trained from scratch on our training split (SPEC section 8).

Public API (contract):
    build_unet(base=32) -> torch.nn.Module
    train(train_ids, val_ids, input_kind='raw'|'enhanced', epochs=40, ...) -> model, history
    predict(model, img) -> probability map (same shape as img)

Architecture: 4 down / 4 up levels, base 32 channels, batch norm, input 1x256x256, one output
channel. The network returns LOGITS; the sigmoid is applied inside the loss and in predict()
(numerically more stable than a sigmoid layer followed by BCE, same model).
Training: BCE + Dice loss, Adam (lr 1e-3), batch 16, up to 40 epochs, early stopping on val Dice
(patience 8), augmentation = horizontal flip and rotation within +-10 degrees, seed 42.
No pretrained weights are used anywhere.
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import data, pipeline

NET_SIZE = 256
INPUT_KINDS = ("raw", "enhanced")
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = REPO_ROOT / "results"
DEFAULT_CACHE = REPO_ROOT / "data" / "cache"


# --------------------------------------------------------------------------- model
class DoubleConv(nn.Sequential):
    """(3x3 conv -> batch norm -> ReLU) twice."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    """Encoder (4 x [DoubleConv, max-pool]) -> bottleneck -> decoder (4 x [up-conv, concat skip, DoubleConv])."""

    def __init__(self, base: int = 32, levels: int = 4):
        super().__init__()
        chans = [base * 2 ** k for k in range(levels + 1)]          # 32, 64, 128, 256, 512
        self.encoders = nn.ModuleList()
        c_prev = 1
        for c in chans[:-1]:
            self.encoders.append(DoubleConv(c_prev, c))
            c_prev = c
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(chans[-2], chans[-1])
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for c in reversed(chans[:-1]):
            self.ups.append(nn.ConvTranspose2d(c * 2, c, 2, stride=2))
            self.decoders.append(DoubleConv(c * 2, c))
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = up(x)
            x = dec(torch.cat([skip, x], dim=1))
        return self.head(x)  # logits


def build_unet(base: int = 32) -> nn.Module:
    return UNet(base=base, levels=4)


# --------------------------------------------------------------------------- loss
def dice_loss(prob: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Soft Dice loss, averaged over the batch. 0 for a perfect prediction."""
    dims = tuple(range(1, prob.ndim))
    inter = (prob * target).sum(dims)
    denom = prob.sum(dims) + target.sum(dims)
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCE (on logits) + soft Dice loss."""
    logits = logits.float()
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(torch.sigmoid(logits), target)


# --------------------------------------------------------------------------- data
def to_net_size(img: np.ndarray) -> np.ndarray:
    """Downsample an image to 256x256 with INTER_AREA."""
    if img.shape == (NET_SIZE, NET_SIZE):
        return img.astype(np.float32)
    return cv2.resize(img.astype(np.float32), (NET_SIZE, NET_SIZE), interpolation=cv2.INTER_AREA)


def mask_to_net_size(mask: np.ndarray) -> np.ndarray:
    """Downsample a mask to 256x256 with INTER_NEAREST."""
    if mask.shape == (NET_SIZE, NET_SIZE):
        return mask.astype(bool)
    return cv2.resize(mask.astype(np.uint8), (NET_SIZE, NET_SIZE), interpolation=cv2.INTER_NEAREST).astype(bool)


def make_input(img: np.ndarray, input_kind: str, cfg: dict | None = None) -> np.ndarray:
    """Network input at full resolution: the raw slice, or the classical pipeline output of M1 + M2."""
    if input_kind == "raw":
        return img
    if input_kind == "enhanced":
        if cfg is None:
            cfg = pipeline.load_best_params()
        return pipeline.run(img, pipeline.make_cfg(cfg, True, True, False))["contrast"]
    raise ValueError(f"input_kind must be one of {INPUT_KINDS}")


def _prepare_one(args):
    slice_id, input_kind, cfg, root = args
    rec = data.load_dataset(root, ids=[slice_id])[0]
    x = to_net_size(make_input(rec["image"], input_kind, cfg))
    return x.astype(np.float16), mask_to_net_size(rec["mask"])


def prepare_arrays(ids, input_kind: str = "raw", root=data.DEFAULT_RAW, results_dir=DEFAULT_RESULTS,
                   cache_dir=DEFAULT_CACHE, workers: int = 0, tag: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Images (N, 256, 256) float32 and masks (N, 256, 256) bool for the given slice ids.

    The arrays are cached in data/cache/ (git-ignored) because the 'enhanced' input needs the
    classical pipeline for every slice.
    """
    ids = list(ids)
    cfg = pipeline.load_best_params(results_dir) if input_kind == "enhanced" else None
    cache = None
    if cache_dir is not None and tag:
        cache = Path(cache_dir) / f"unet_{input_kind}_{tag}.npz"
        if cache.exists():
            z = np.load(cache, allow_pickle=False)
            if list(z["ids"]) == ids and str(z["cfg"]) == repr(cfg):
                return z["images"].astype(np.float32), z["masks"]
    jobs = [(i, input_kind, cfg, str(root)) for i in ids]
    if workers and workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_prepare_one, jobs, chunksize=8))
    else:
        results = [_prepare_one(j) for j in jobs]
    images = np.stack([r[0] for r in results])
    masks = np.stack([r[1] for r in results])
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, ids=np.array(ids), cfg=np.array(repr(cfg)), images=images, masks=masks)
    return images.astype(np.float32), masks


class SliceDataset(Dataset):
    """256x256 slices and masks; horizontal flips and rotations within +-10 degrees when augment=True."""

    def __init__(self, images: np.ndarray, masks: np.ndarray, augment: bool = False, seed: int = data.SEED,
                 max_angle: float = 10.0):
        assert len(images) == len(masks)
        self.images = images
        self.masks = masks
        self.augment = augment
        self.max_angle = max_angle
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, k: int):
        img = np.asarray(self.images[k], dtype=np.float32)
        mask = np.asarray(self.masks[k]).astype(np.uint8)
        if self.augment:
            if self.rng.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            angle = float(self.rng.uniform(-self.max_angle, self.max_angle))
            h, w = img.shape
            rot = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), angle, 1.0)
            img = cv2.warpAffine(np.ascontiguousarray(img), rot, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            mask = cv2.warpAffine(np.ascontiguousarray(mask), rot, (w, h), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        x = torch.from_numpy(np.ascontiguousarray(img))[None]
        y = torch.from_numpy(np.ascontiguousarray(mask).astype(np.float32))[None]
        return x, y


# --------------------------------------------------------------------------- training
def seed_everything(seed: int = data.SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def pick_device(device=None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def batch_dice(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Hard Dice per sample (two empty masks give 1)."""
    pred = pred.float().flatten(1)
    target = target.float().flatten(1)
    inter = (pred * target).sum(1)
    denom = pred.sum(1) + target.sum(1)
    return torch.where(denom > 0, 2 * inter / denom.clamp(min=1), torch.ones_like(denom))


@torch.no_grad()
def evaluate_loader(model, loader, device) -> tuple[float, float]:
    """Mean loss and mean per-slice Dice (threshold 0.5) over a loader."""
    model.eval()
    losses, dices, n = 0.0, 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x)
        losses += float(bce_dice_loss(logits, y)) * len(x)
        dices += float(batch_dice(torch.sigmoid(logits.float()) > 0.5, y).sum())
        n += len(x)
    return losses / max(n, 1), dices / max(n, 1)


def train(train_ids, val_ids, input_kind: str = "raw", epochs: int = 40, batch_size: int = 16, lr: float = 1e-3,
          patience: int = 8, base: int = 32, seed: int = data.SEED, device=None, root=data.DEFAULT_RAW,
          results_dir=DEFAULT_RESULTS, cache_dir=DEFAULT_CACHE, workers: int = 0, save: bool = True,
          verbose: bool = True, arrays=None):
    """Train a U-Net from scratch. Returns (model with the best val-Dice weights, history list).

    arrays: optional ((train_images, train_masks), (val_images, val_masks)) at 256x256 to skip
    loading from disk (used by the tests).
    history: one dict per epoch with epoch, train_loss, val_loss, val_dice, seconds.
    """
    if input_kind not in INPUT_KINDS:
        raise ValueError(f"input_kind must be one of {INPUT_KINDS}")
    seed_everything(seed)
    device = pick_device(device)
    if arrays is None:
        tr = prepare_arrays(train_ids, input_kind, root, results_dir, cache_dir, workers, tag="train")
        va = prepare_arrays(val_ids, input_kind, root, results_dir, cache_dir, workers, tag="val")
    else:
        tr, va = arrays
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(SliceDataset(*tr, augment=True, seed=seed), batch_size=batch_size, shuffle=True,
                              generator=gen, drop_last=len(tr[0]) > batch_size)
    val_loader = DataLoader(SliceDataset(*va, augment=False), batch_size=batch_size, shuffle=False)

    model = build_unet(base).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    history, best_dice, best_state, bad = [], -1.0, None, 0
    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        total, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
            loss = bce_dice_loss(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss) * len(x)
            n += len(x)
        val_loss, val_dice = evaluate_loader(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": total / max(n, 1), "val_loss": val_loss,
                        "val_dice": val_dice, "seconds": time.perf_counter() - t0})
        improved = val_dice > best_dice
        if improved:
            best_dice, bad = val_dice, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if verbose:
            h = history[-1]
            print(f"[unet {input_kind}] epoch {epoch:2d}  train {h['train_loss']:.4f}  val {h['val_loss']:.4f}  "
                  f"val Dice {h['val_dice']:.4f}{' *' if improved else ''}  ({h['seconds']:.1f} s)", flush=True)
        if bad >= patience:
            if verbose:
                print(f"[unet {input_kind}] early stopping at epoch {epoch} (best val Dice {best_dice:.4f})")
            break
    train_seconds = time.perf_counter() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    for h in history:
        h["best_val_dice"] = best_dice
        h["train_seconds_total"] = train_seconds
    if save:
        import pandas as pd
        results_dir = Path(results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(results_dir / f"unet_history_{input_kind}.csv", index=False)
        torch.save({"state_dict": model.state_dict(), "base": base, "input_kind": input_kind,
                    "best_val_dice": best_dice}, results_dir / f"unet_{input_kind}.pt")
    return model, history


# --------------------------------------------------------------------------- inference
def load_model(path, device=None) -> nn.Module:
    device = pick_device(device)
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_unet(ckpt.get("base", 32)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


@torch.no_grad()
def predict(model: nn.Module, img: np.ndarray) -> np.ndarray:
    """Tumor probability map for one slice.

    img is the network input at any resolution (the raw slice or the M1+M2 output, matching how
    the model was trained). It is downsampled to 256x256 (INTER_AREA); the probabilities are
    upsampled back to img.shape with nearest neighbour.
    """
    device = next(model.parameters()).device
    x = torch.from_numpy(to_net_size(np.asarray(img, dtype=np.float32)))[None, None].to(device)
    model.eval()
    prob = torch.sigmoid(model(x).float())[0, 0].cpu().numpy()
    if prob.shape != img.shape:
        prob = cv2.resize(prob, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    return prob.astype(np.float32)


def predict_mask(model: nn.Module, img: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return predict(model, img) > threshold
