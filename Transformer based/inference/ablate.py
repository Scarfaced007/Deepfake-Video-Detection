"""
Modality ablation: fused vs video-only vs audio-only.

Usage:
    .venv/Scripts/python inference/ablate.py --val-dir ./data/real/val --ckpt ./checkpoints_real/best_model_30ep.pt
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from run_simple import SimpleDataset, SimpleMultimodalModel, CONFIG


def run_split(model, loader, device, mode: str):
    all_preds, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for video, audio, labels in loader:
            video = video.to(device)
            audio = audio.to(device)
            if mode == "video":
                audio = torch.zeros_like(audio)
            elif mode == "audio":
                video = torch.zeros_like(video)
            logits = model(video, audio)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())
    acc = accuracy_score(all_labels, all_preds) * 100
    f1 = f1_score(all_labels, all_preds, average="weighted")
    cm = confusion_matrix(all_labels, all_preds)
    return acc, f1, cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = SimpleMultimodalModel(CONFIG).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    print(f"Loaded {args.ckpt} (epoch {ckpt.get('epoch', '?')})")

    ds = SimpleDataset(args.val_dir, CONFIG, train=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"Val files: {len(ds)}")

    print("\n" + "=" * 55)
    print(f"{'Modality':<12} {'Accuracy':>10} {'F1':>8}")
    print("=" * 55)
    results = {}
    for mode in ["fused", "video", "audio"]:
        acc, f1, cm = run_split(model, loader, device, mode)
        results[mode] = (acc, f1)
        print(f"{mode:<12} {acc:>9.1f}% {f1:>8.4f}")
    print("=" * 55)

    # Per-modality confusion details for fused
    _, _, cm = run_split(model, loader, device, "fused")
    print("\nFused confusion matrix (rows=true FAKE/REAL, cols=pred FAKE/REAL):")
    print(cm)

    best_single = max(results["video"][0], results["audio"][0])
    gain = results["fused"][0] - best_single
    print(f"\nFusion gain over best single modality: {gain:+.1f}pp")


if __name__ == "__main__":
    main()
