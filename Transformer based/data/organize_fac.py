"""
Organize FakeAVCeleb v1.2 (Kaggle) into balanced train/val splits.

Source: downloads/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2/
  FakeVideo-FakeAudio / FakeVideo-RealAudio / RealVideo-FakeAudio -> FAKE
  RealVideo-RealAudio -> REAL

Output: data/real/{train,val}/{FAKE,REAL}/
Copies files (Windows-safe, no symlinks).

Usage:
    .venv/Scripts/python data/organize_fac.py [--per-class N] [--val-ratio R]
    Defaults: 500 REAL total available; FAKE sampled to match.
"""

import argparse
import os
import random
import shutil
from pathlib import Path

SRC = Path("./downloads/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2")
OUT = Path("./data/real")

FAKE_DIRS = ["FakeVideo-FakeAudio", "FakeVideo-RealAudio", "RealVideo-FakeAudio"]
REAL_DIRS = ["RealVideo-RealAudio"]


def collect(videos_root: Path, subdirs: list) -> list:
    files = []
    for sub in subdirs:
        d = videos_root / sub
        if d.exists():
            files.extend(sorted(d.rglob("*.mp4")))
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=400,
                    help="Videos per class for TRAIN (val takes 20%% extra from remainder)")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)

    fake_all = collect(SRC, FAKE_DIRS)
    real_all = collect(SRC, REAL_DIRS)
    print(f"Found FAKE: {len(fake_all)}, REAL: {len(real_all)}")

    # Stratified FAKE sample across the 3 combos
    per_combo = max(1, args.per_class // len(FAKE_DIRS))
    fake_pick = []
    for sub in FAKE_DIRS:
        combo_files = sorted((SRC / sub).rglob("*.mp4"))
        random.shuffle(combo_files)
        fake_pick.extend(combo_files[:per_combo])
    random.shuffle(fake_pick)

    # REAL: use all if fewer than requested
    random.shuffle(real_all)
    n_real = min(len(real_all), len(fake_pick))
    real_pick = real_all[:n_real]
    fake_pick = fake_pick[:n_real]
    print(f"Using FAKE: {len(fake_pick)}, REAL: {len(real_pick)}")

    # Split
    def split(files):
        files = list(files)
        random.shuffle(files)
        k = max(1, int(len(files) * (1 - args.val_ratio)))
        return files[:k], files[k:]

    for label, files in [("FAKE", fake_pick), ("REAL", real_pick)]:
        tr, va = split(files)
        for split_name, split_files in [("train", tr), ("val", va)]:
            dest = OUT / split_name / label
            dest.mkdir(parents=True, exist_ok=True)
            for src in split_files:
                # Keep combo + ethnicity + gender in filename for per-combo analysis
                # src: .../<COMBO>/<ethnicity>/<men|women>/<id>/<clip>.mp4
                combo = src.parents[3].name
                eth = src.parents[2].name.replace(" ", "")
                gender = src.parents[1].name
                dst = dest / f"{combo}__{eth}__{gender}__{src.parent.name}_{src.name}"
                if not dst.exists():
                    shutil.copy2(src, dst)
            print(f"  {split_name}/{label}: {len(split_files)} videos -> {dest}")

    print(f"\nDone. Data at {OUT.resolve()}")


if __name__ == "__main__":
    main()
