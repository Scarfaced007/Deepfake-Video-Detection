"""
Pretrained-encoder training: ViT-Tiny (ImageNet) + AST-style (AudioSet-init) + fusion MLP.

Reuses the proven SimpleDataset pipeline from run_simple.py (ffmpeg audio,
resized frames). Two stages:
  Stage 1: frozen encoders, train fusion head only.
  Stage 2: unfreeze all, differential learning rates.

Usage:
    .venv/Scripts/python train_pretrained.py --train-dir ./data/real/train --val-dir ./data/real/val \
        --stage1-epochs 10 --stage2-epochs 15 --ckpt ./checkpoints_pre/best_model.pt
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from run_simple import SimpleDataset
from models.multimodal_model import MultimodalDeepfakeDetector


def build_config(seq_len=8, frame_size=224, n_mels=128, duration=10.0,
                 batch_size=4, epochs=10, spatial_layers=4, temporal_layers=2):
    return {
        "model": {
            "video_encoder": {
                "type": "vit_tiny",
                "pretrained": "imagenet21k",
                "freeze_backbone": True,
                "temporal_dim": 384,
                "spatial_layers": spatial_layers,
                "temporal_layers": temporal_layers,
                "temporal_max_len": 32,
                "temporal_heads": 4,
                "dropout": 0.1,
            },
            "audio_encoder": {
                "type": "ast_small",
                "pretrained": "audioset",
                "freeze_backbone": True,
                "audio_dim": 384,
                "sample_rate": 16000,
                "n_mels": n_mels,
                "n_fft": 1024,
                "hop_length": 512,
                "max_audio_len": 160000,
                "dropout": 0.1,
            },
            "fusion": {
                "type": "concat_mlp",
                "hidden_dim": 256,
                "dropout": 0.3,
                "num_classes": 2,
            },
        },
        "data": {
            "video": {"sequence_length": seq_len, "frame_size": frame_size},
            "audio": {"duration": duration, "sample_rate": 16000},
        },
        "training": {
            "batch_size": batch_size,
            "epochs": epochs,
            "gradient_checkpointing": True,
        },
    }


def run_epoch(model, loader, device, criterion, optimizer, scaler, use_amp,
              train: bool, vox_iter=None, vox_w=0.0):
    import torchaudio
    model.train(train)
    total_loss, correct, total = 0.0, 0, 0
    ctx = torch.no_grad() if not train else torch.enable_grad()
    with ctx:
        pbar = tqdm(loader, desc="train" if train else "val")
        for video, audio, labels in pbar:
            video = video.to(device)
            audio = audio.to(device)
            labels = labels.to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(video, audio)
                loss = criterion(logits, labels)
                if train and vox_iter is not None and vox_w > 0:
                    # VoxCeleb REAL-only audio: aux loss on the audio head.
                    # Touches only the audio encoder + audio head, never fusion.
                    v_audio, v_labels = next(vox_iter)
                    v_audio = v_audio.to(device)
                    v_labels = v_labels.to(device)
                    a_feat = model.audio_encoder(
                        v_audio, use_checkpoint=model.use_checkpoint)
                    v_logits = model.audio_head(a_feat)
                    loss = loss + vox_w * criterion(v_logits, v_labels)
            if train:
                optimizer.zero_grad()
                if scaler:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            if train:
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})
    return total_loss / max(1, total), correct / max(1, total) * 100


class CachedDataset(torch.utils.data.Dataset):
    """Reads build_cache.py output: JPEG frames + mel.pt. No cv2/ffmpeg."""

    def __init__(self, cache_root: str, split: str):
        import glob as _glob
        from pathlib import Path as _P
        self.items = []
        self.files = []  # compat with per_combo_eval (needs .name with combo)
        for label, y in [("FAKE", 0), ("REAL", 1)]:
            for mel in sorted(_glob.glob(
                    os.path.join(cache_root, split, label, "*", "mel.pt"))):
                self.items.append((os.path.dirname(mel), y))
                self.files.append(_P(os.path.dirname(mel) + ".mp4"))
        print(f"CachedDataset({split}): {len(self.items)} clips from {cache_root}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        import glob as _glob
        d, label = self.items[idx]
        frames = []
        for fp in sorted(_glob.glob(os.path.join(d, "frame_*.jpg"))):
            f = cv2.imread(fp)
            frames.append(f)
        t = torch.stack([torch.from_numpy(f).permute(2, 0, 1).float() / 255.0
                         for f in frames])
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        video = (t - mean) / std
        mel = torch.load(os.path.join(d, "mel.pt"))
        return video, mel, label


class VoxDataset(torch.utils.data.Dataset):
    """Audio-only VoxCeleb clips, all REAL. Batches feed the aux audio head."""

    def __init__(self, root: str, n_mels=128, duration=10.0, sr=16000):
        import glob as _glob
        self.files = sorted(_glob.glob(os.path.join(root, "**", "*.wav"),
                                       recursive=True))
        self.n_mels = n_mels
        self.audio_len = int(sr * duration)
        self.sr = sr
        print(f"VoxDataset: {len(self.files)} clips from {root}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        import wave
        import torchaudio
        with wave.open(self.files[idx], "r") as wf:
            raw = wf.readframes(wf.getnframes())
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if len(audio) < self.audio_len:
            audio = np.pad(audio, (0, self.audio_len - len(audio)))
        else:
            audio = audio[:self.audio_len]
        wav = torch.from_numpy(audio).unsqueeze(0)
        mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sr, n_mels=self.n_mels, n_fft=512,
            hop_length=512)(wav)
        mel = torchaudio.transforms.AmplitudeToDB()(mel)
        return mel, 1


def train_stage(model, train_loader, val_loader, device, config, epochs, lr,
                name, ckpt_path, vox_loader=None, vox_w=0.0, class_w_real=1.5):
    import itertools
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, class_w_real]).to(device))
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        vox_iter = itertools.cycle(vox_loader) if vox_loader else None
        tr_loss, tr_acc = run_epoch(model, train_loader, device, criterion,
                                    optimizer, scaler, use_amp, train=True,
                                    vox_iter=vox_iter, vox_w=vox_w)
        va_loss, va_acc = run_epoch(model, val_loader, device, criterion,
                                    optimizer, scaler, use_amp, train=False)
        scheduler.step()
        print(f"[{name}] Epoch {epoch}/{epochs}: "
              f"Train Loss={tr_loss:.4f} Acc={tr_acc:.1f}% | "
              f"Val Loss={va_loss:.4f} Acc={va_acc:.1f}%")
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({"epoch": epoch, "stage": name,
                        "model_state_dict": model.state_dict(),
                        "val_acc": va_acc}, ckpt_path)
            print(f"  → Saved best (Val Acc: {va_acc:.1f}%)")
    return best_acc


@torch.no_grad()
def per_combo_eval(model, val_dir, device, config, batch_size=4, val_ds=None):
    from collections import defaultdict
    ds = val_ds or SimpleDataset(val_dir, config, train=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    model.eval()
    stats = defaultdict(lambda: [0, 0])
    for i, (video, audio, labels) in enumerate(loader):
        combo = ds.files[i].name.split("__")[0] if "__" in ds.files[i].name else "UNKNOWN"
        pred = model(video.to(device), audio.to(device)).argmax(dim=1).item()
        stats[combo][1] += 1
        if pred == labels.item():
            stats[combo][0] += 1
    print(f"\n{'Combo':<24} {'n':>4} {'acc':>8}")
    print("=" * 40)
    tot_c = tot_t = 0
    for combo in sorted(stats):
        c, t = stats[combo]
        tot_c += c
        tot_t += t
        print(f"{combo:<24} {t:>4} {c/t*100:>7.1f}%")
    print("=" * 40)
    print(f"Overall: {tot_c/tot_t*100:.1f}% ({tot_c}/{tot_t})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--stage1-epochs", type=int, default=10)
    ap.add_argument("--stage2-epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=8)
    ap.add_argument("--cache-dir", default=None,
                    help="build_cache.py output root (uses CachedDataset, fast)")
    ap.add_argument("--ckpt", default="./checkpoints_pre/best_model.pt")
    ap.add_argument("--skip-stage2", action="store_true")
    ap.add_argument("--vox-dir", default=None,
                    help="VoxCeleb wav root for aux audio REAL training")
    ap.add_argument("--vox-w", type=float, default=0.5,
                    help="Weight of aux VoxCeleb REAL loss (0 = off)")
    ap.add_argument("--spatial-layers", type=int, default=4)
    ap.add_argument("--temporal-layers", type=int, default=2)
    ap.add_argument("--class-w-real", type=float, default=1.5,
                    help="Loss weight for REAL class (raise when REAL is minority)")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    config = build_config(seq_len=args.seq_len, batch_size=args.batch_size,
                          spatial_layers=args.spatial_layers,
                          temporal_layers=args.temporal_layers)
    # Dataset config compatible with SimpleDataset
    ds_config = {"video": {"sequence_length": args.seq_len, "frame_size": 224},
                 "audio": {"duration": 10.0, "sample_rate": 16000, "n_mels": 128}}

    if args.cache_dir:
        train_ds = CachedDataset(args.cache_dir, "train")
        val_ds = CachedDataset(args.cache_dir, "val")
    else:
        train_ds = SimpleDataset(args.train_dir, ds_config, train=True)
        val_ds = SimpleDataset(args.val_dir, ds_config, train=False)

    # Balanced batches via sampler (no loss distortion): each class sampled
    # proportional to 1/count, so 6:1 data yields ~1:1 batches.
    def _labels(ds):
        if hasattr(ds, "items"):  # CachedDataset: [(dir, label)]
            return [y for _, y in ds.items]
        return list(ds.labels)  # SimpleDataset
    from torch.utils.data import WeightedRandomSampler
    _counts = {}
    for _y in _labels(train_ds):
        _counts[_y] = _counts.get(_y, 0) + 1
    _w = [1.0 / _counts[_y] for _y in _labels(train_ds)]
    _sampler = WeightedRandomSampler(_w, len(_w), replacement=True)
    print(f"Balanced sampler ON: class counts {_counts}")
    # num_workers=8 keeps the GPU fed (dataset does CPU ffmpeg decode);
    # 0 starves the 5060 and drops utilization to near-zero between batches.
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              sampler=_sampler, num_workers=8,
                              persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=8, persistent_workers=True)
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    model = MultimodalDeepfakeDetector(config).to(device)
    params = model.count_parameters()
    print(f"Params: total={params['total']:,}, trainable={params['trainable']:,}")

    os.makedirs(os.path.dirname(args.ckpt) or ".", exist_ok=True)

    # VoxCeleb aux REAL audio (stage 1 + 2): widens the audio branch's
    # notion of "real" to mic/room conditions. Fusion head never sees it.
    vox_loader = None
    if args.vox_dir and args.vox_w > 0:
        vox_ds = VoxDataset(args.vox_dir)
        vox_loader = DataLoader(vox_ds, batch_size=args.batch_size,
                                shuffle=True, num_workers=0)
        print(f"VoxCeleb aux ON (w={args.vox_w})")

    print("\n--- STAGE 1: fusion head only (encoders frozen) ---")
    model.freeze_encoders()
    train_stage(model, train_loader, val_loader, device, config,
                args.stage1_epochs, lr=1e-3, name="stage1", ckpt_path=args.ckpt,
                vox_loader=vox_loader, vox_w=args.vox_w,
                class_w_real=args.class_w_real)

    if not args.skip_stage2:
        print("\n--- STAGE 2: full fine-tune (differential LR) ---")
        model.unfreeze_encoders()
        # Differential LR: encoders 1e-5, fusion 1e-4
        enc_params = list(model.video_encoder.parameters()) + list(model.audio_encoder.parameters())
        optimizer = None
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor([1.0, args.class_w_real]).to(device))
        use_amp = torch.cuda.is_available()
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
        opt = optim.AdamW([{"params": enc_params, "lr": 1e-5},
                           {"params": list(model.fusion.parameters()) +
                                      list(model.video_head.parameters()) +
                                      list(model.audio_head.parameters()),
                            "lr": 1e-4}],
                          weight_decay=0.05)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.stage2_epochs))
        best_acc = 0.0
        ckpt = torch.load(args.ckpt, map_location=device)
        best_acc = ckpt.get("val_acc", 0.0)
        import itertools as _it
        for epoch in range(1, args.stage2_epochs + 1):
            vox_iter = _it.cycle(vox_loader) if vox_loader else None
            tr_loss, tr_acc = run_epoch(model, train_loader, device, criterion,
                                        opt, scaler, use_amp, train=True,
                                        vox_iter=vox_iter, vox_w=args.vox_w)
            va_loss, va_acc = run_epoch(model, val_loader, device, criterion,
                                        opt, scaler, use_amp, train=False)
            sched.step()
            print(f"[stage2] Epoch {epoch}/{args.stage2_epochs}: "
                  f"Train Loss={tr_loss:.4f} Acc={tr_acc:.1f}% | "
                  f"Val Loss={va_loss:.4f} Acc={va_acc:.1f}%")
            if va_acc > best_acc:
                best_acc = va_acc
                torch.save({"epoch": epoch, "stage": "stage2",
                            "model_state_dict": model.state_dict(),
                            "val_acc": va_acc}, args.ckpt)
                print(f"  → Saved best (Val Acc: {va_acc:.1f}%)")

    print("\n--- Per-combo eval (best checkpoint) ---")
    best = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(best["model_state_dict"])
    print(f"Best from {best.get('stage')} epoch {best.get('epoch')} (Val Acc: {best.get('val_acc'):.1f}%)")
    per_combo_eval(model, args.val_dir, device, ds_config, val_ds=val_ds)

    el = time.time() - t0
    print(f"\nDone in {int(el//60)}m {int(el%60)}s. Checkpoint: {args.ckpt}")


if __name__ == "__main__":
    main()
