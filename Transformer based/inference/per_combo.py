"""
Per-combo evaluation: accuracy broken down by FakeAVCeleb manipulation combo.

Usage:
    .venv/Scripts/python inference/per_combo.py --val-dir ./data/real/val --ckpt ./checkpoints_real/best_model_30ep.pt
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader

from run_simple import SimpleDataset, SimpleMultimodalModel, CONFIG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SimpleMultimodalModel(CONFIG).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    ds = SimpleDataset(args.val_dir, CONFIG, train=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    # combo -> [correct, total]; also per-mode
    stats = defaultdict(lambda: {"fused": [0, 0], "video": [0, 0], "audio": [0, 0]})

    with torch.no_grad():
        for i, (video, audio, labels) in enumerate(loader):
            fname = ds.files[i].name
            combo = fname.split("__")[0] if "__" in fname else "UNKNOWN"
            video = video.to(device)
            audio = audio.to(device)
            label = labels.item()

            for mode, (v, a) in {
                "fused": (video, audio),
                "video": (video, torch.zeros_like(audio)),
                "audio": (torch.zeros_like(video), audio),
            }.items():
                pred = model(v, a).argmax(dim=1).item()
                stats[combo][mode][1] += 1
                if pred == label:
                    stats[combo][mode][0] += 1

    print(f"\n{'Combo':<24} {'n':>4} {'fused':>8} {'video':>8} {'audio':>8}")
    print("=" * 60)
    for combo in sorted(stats):
        row = stats[combo]
        n = row["fused"][1]
        cells = []
        for mode in ["fused", "video", "audio"]:
            c, t = row[mode]
            cells.append(f"{c/t*100:>7.1f}%")
        print(f"{combo:<24} {n:>4} {cells[0]} {cells[1]} {cells[2]}")
    print("=" * 60)
    print("video/audio columns zero the other modality (crude ablation).")


if __name__ == "__main__":
    main()
