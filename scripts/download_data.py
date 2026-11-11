"""Download the Figshare brain tumor dataset (Cheng, CC BY 4.0) into data/raw/.

Source: https://doi.org/10.6084/m9.figshare.1512427
Usage:  python scripts/download_data.py [--root data/raw]

Downloads the four zip archives (about 880 MB), checks their md5 sums and
extracts the 3064 .mat files. Files that are already present are skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

FILES = [
    ("brainTumorDataPublic_1-766.zip", "https://ndownloader.figshare.com/files/3381290",
     "74b949ad33f042e6e103523091cd1428"),
    ("brainTumorDataPublic_767-1532.zip", "https://ndownloader.figshare.com/files/3381296",
     "7e8a875500d2c8a346f270538e29890e"),
    ("brainTumorDataPublic_1533-2298.zip", "https://ndownloader.figshare.com/files/3381293",
     "8227bf6080cb71f15a88be8d25c79ae7"),
    ("brainTumorDataPublic_2299-3064.zip", "https://ndownloader.figshare.com/files/3381302",
     "b378a80d6174e5317d59eb28430c6652"),
]
N_SLICES = 3064


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total and done % (20 << 20) < (1 << 20):
                print(f"  {dest.name}: {done / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--keep-zips", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)

    if len(list(root.glob("*.mat"))) >= N_SLICES:
        print(f"{root} already holds {N_SLICES} .mat files, nothing to do.")
        return 0

    for name, url, checksum in FILES:
        zpath = root / name
        if not zpath.exists() or md5(zpath) != checksum:
            print(f"Downloading {name} ...", flush=True)
            download(url, zpath)
        got = md5(zpath)
        if got != checksum:
            print(f"md5 mismatch for {name}: {got} != {checksum}", file=sys.stderr)
            return 1
        with zipfile.ZipFile(zpath) as z:
            members = [m for m in z.namelist() if m.endswith(".mat")]
            for m in members:
                target = root / Path(m).name
                if not target.exists():
                    with z.open(m) as src, open(target, "wb") as dst:
                        dst.write(src.read())
        print(f"  extracted {len(members)} files from {name}", flush=True)
        if not args.keep_zips:
            zpath.unlink()

    n = len(list(root.glob("*.mat")))
    print(f"Done: {n} .mat files in {root}")
    return 0 if n == N_SLICES else 1


if __name__ == "__main__":
    raise SystemExit(main())
