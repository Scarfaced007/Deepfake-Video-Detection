"""
Organize full-scale split: ALL RealVideo-RealAudio + stratified FAKE sample.

FakeAVCeleb_v1.2 has 500 unique REALs vs 21,060 FAKEs. Using all FAKEs
would create a 40:1 imbalance the model answers by memorizing 350 reals,
so FAKE is capped at a stratified sample (hard combo represented
proportionally) and the minority is compensated with loss weights.

Output: data/full/{train,val}/{FAKE,REAL}/
Usage:
    .venv/Scripts/python data/organize_full.py [--fake-total 3000] [--real-train 400]
"""

import argparse
import random
import shutil
from pathlib import Path

SRC = Path("./downloads/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2")
OUT = Path("./data/full")

FAKE_DIRS = ["FakeVideo-FakeAudio", "FakeVideo-RealAudio", "RealVideo-FakeAudio"]
REAL_DIRS = ["RealVideo-RealAudio"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake-total", type=int, default=3000)
    ap.add_argument("--real-train", type=int, default=400)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()
    random.seed(args.seed)

    fake_by_combo = {}
    for sub in FAKE_DIRS:
        files = sorted((SRC / sub).rglob("*.mp4"))
        fake_by_combo[sub] = files
    real_all = []
    for sub in REAL_DIRS:
        real_all.extend(sorted((SRC / sub).rglob("*.mp4")))
    random.shuffle(real_all)

    n_fake = sum(len(v) for v in fake_by_combo.values())
    print(f"Found FAKE: {n_fake}, REAL: {len(real_all)}")

    # Stratified FAKE sample (proportional to combo sizes)
    fake_pick = []
    for sub, files in fake_by_combo.items():
        k = max(1, int(args.fake_total * len(files) / n_fake))
        fs = list(files)
        random.shuffle(fs)
        fake_pick.extend(fs[:k])
    random.shuffle(fake_pick)
    print(f"FAKE sample: {len(fake_pick)}")

    # Split: REAL first (scarce), then FAKE
    real_train, real_val = real_all[:args.real_train], real_all[args.real_train:]
    n_val_fake = max(50, int(0.2 * len(fake_pick)))
    fake_val, fake_train = fake_pick[:n_val_fake], fake_pick[n_val_fake:]

    # Filenames keep combo for per-combo eval
    def dest_name(src: Path) -> str:
        combo = src.parents[3].name
        eth = src.parents[2].name.replace(" ", "")
        gender = src.parents[1].name
        return f"{combo}__{eth}__{gender}__{src.parent.name}_{src.name}"

    for label, tr, va in [("FAKE", fake_train, fake_val),
                          ("REAL", real_train, real_val)]:
        for split_name, split_files in [("train", tr), ("val", va)]:
            dest = OUT / split_name / label
            dest.mkdir(parents=True, exist_ok=True)
            for src in split_files:
                dst = dest / dest_name(src)
                if not dst.exists():
                    shutil.copy2(src, dst)
            print(f"  {split_name}/{label}: {len(split_files)} -> {dest}")

    print(f"\nDone. Train FAKE/REAL imbalance: "
          f"{len(fake_train)}/{len(real_train)} = "
          f"{len(fake_train)/max(1, len(real_train)):.1f}:1 "
          f"(compensate with --class-w-real)")


if __name__ == "__main__":
    main()
