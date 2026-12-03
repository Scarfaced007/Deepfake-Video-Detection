"""
Simplified End-to-End Pipeline (No Face Extraction)
====================================================
Uses full video frames instead of face crops — no MTCNN dependency.
This is the most likely to work on first run.

Usage:
    python run_simple.py
"""

import os
import sys
import time
import subprocess
import shutil
from pathlib import Path
from datetime import datetime

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# =============================================================================
# Configuration
# =============================================================================

CONFIG = {
    "video": {
        "sequence_length": 8,
        "frame_size": 112,  # Smaller for speed
    },
    "audio": {
        "duration": 5.0,
        "sample_rate": 16000,
        "n_mels": 64,  # Reduced
    },
    "model": {
        "video_dim": 128,
        "audio_dim": 128,
        "fusion_dim": 64,
        "num_classes": 2,
    },
    "training": {
        "epochs": 10,
        "lr": 0.001,
        "batch_size": 4,
        "warmup_epochs": 2,
    }
}

NUM_SAMPLES = 50  # Per class
RANDOM_SEED = 42


# =============================================================================
# Step 1: Generate Synthetic Data
# =============================================================================

def generate_data(output_dir: str, num_per_class: int = 50):
    """Generate synthetic videos with audio."""
    import wave
    
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("STEP 1: Generating Synthetic Data")
    print("="*60)
    
    total = 0
    
    for label_name in ["FAKE", "REAL"]:
        label_dir = output / label_name
        label_dir.mkdir(exist_ok=True)
        
        for i in range(num_per_class):
            video_path = label_dir / f"synth_{label_name.lower()}_{i:04d}.mp4"
            
            if video_path.exists():
                total += 1
                continue
            
            # Create video
            h, w = 240, 320
            fps = 30
            num_frames = 80
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(video_path), fourcc, fps, (w, h))
            
            for f in range(num_frames):
                if label_name == "FAKE":
                    frame = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
                    x = np.random.randint(50, 200)
                    y = np.random.randint(50, 150)
                    color = tuple(np.random.randint(100, 255, 3).tolist())
                    cv2.rectangle(frame, (x, y), (x+80, y+100), color, -1)
                else:
                    frame = np.zeros((h, w, 3), dtype=np.uint8)
                    for yy in range(h):
                        frame[yy, :, 0] = int(100 + 50 * np.sin(2 * np.pi * yy / h + f * 0.05))
                        frame[yy, :, 1] = int(120 + 40 * np.cos(2 * np.pi * yy / h + f * 0.05))
                        frame[yy, :, 2] = int(140 + 30 * np.sin(4 * np.pi * yy / h + f * 0.05))
                    cv2.rectangle(frame, (100, 75), (180, 175), (200, 180, 160), -1)
                    cv2.circle(frame, (125, 110), 8, (255, 255, 255), -1)
                    cv2.circle(frame, (155, 110), 8, (255, 255, 255), -1)
                
                out.write(frame)
            
            out.release()
            
            # Create audio
            wav_path = video_path.with_suffix('.wav')
            duration = 5.0
            sr = 16000
            num_sr = int(sr * duration)
            
            t = np.linspace(0, duration, num_sr)
            if label_name == "FAKE":
                audio = np.sin(2 * np.pi * 440 * t) * 0.3
                for j in range(0, len(audio), sr):
                    freq = np.random.choice([220, 440, 880, 1760])
                    end = min(j + sr, len(audio))
                    audio[j:end] = np.sin(2 * np.pi * freq * t[j:end]) * 0.3
            else:
                audio = np.sin(2 * np.pi * 440 * t) * 0.3
            
            audio = (audio * 32767).astype(np.int16)
            
            with wave.open(str(wav_path), 'w') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(audio.tobytes())
            
            # Combine (no shell redirect - Windows compatible)
            final_path = video_path.with_name(video_path.stem + '_av.mp4')
            result = subprocess.run(
                ['ffmpeg', '-y', '-v', 'error',
                 '-i', str(video_path), '-i', str(wav_path),
                 '-c:v', 'copy', '-c:a', 'aac', str(final_path)],
                capture_output=True
            )
            
            if result.returncode == 0:
                video_path.unlink()
                wav_path.unlink()
                final_path.rename(video_path)
            
            total += 1
            if (i + 1) % 10 == 0:
                print(f"  Generated {i+1}/{num_per_class} {label_name}")
    
    print(f"✅ Generated {total} videos")
    return total


# =============================================================================
# Step 2: Split Data
# =============================================================================

def split_data(data_dir: str, val_ratio: float = 0.2):
    """Split into train/val."""
    import random
    random.seed(RANDOM_SEED)
    
    data_path = Path(data_dir)
    
    print("\n" + "="*60)
    print("STEP 2: Splitting Train/Val")
    print("="*60)
    
    for label in ["FAKE", "REAL"]:
        label_dir = data_path / label
        if not label_dir.exists():
            continue
        
        videos = list(label_dir.glob("*.mp4"))
        random.shuffle(videos)
        
        split_idx = max(1, int(len(videos) * (1 - val_ratio)))
        
        for split_name, split_videos in [("train", videos[:split_idx]), ("val", videos[split_idx:])]:
            split_dir = data_path.parent / split_name / label
            split_dir.mkdir(parents=True, exist_ok=True)
            
            for video in split_videos:
                dest = split_dir / video.name
                if not dest.exists():
                    try:
                        os.symlink(video.resolve(), dest)
                    except OSError:
                        shutil.copy2(video, dest)
            
            print(f"  {split_name}/{label}: {len(split_videos)} videos")


# =============================================================================
# Step 3: Dataset Class
# =============================================================================

class SimpleDataset(Dataset):
    """Simple dataset without face extraction."""
    
    def __init__(self, data_dir: str, config: dict, train: bool = True):
        self.data_dir = Path(data_dir)
        self.config = config
        self.train = train
        
        self.video_len = config["video"]["sequence_length"]
        self.frame_size = config["video"]["frame_size"]
        self.audio_len = int(config["audio"]["duration"] * config["audio"]["sample_rate"])
        self.n_mels = config["audio"]["n_mels"]
        
        # Load file list
        self.files = []
        self.labels = []
        
        for label_idx, label_name in enumerate(["FAKE", "REAL"]):
            label_dir = self.data_dir / label_name
            if label_dir.exists():
                for f in label_dir.glob("*.mp4"):
                    self.files.append(f)
                    self.labels.append(label_idx)
        
        print(f"  {'Train' if train else 'Val'}: {len(self.files)} files")
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        video_path = str(self.files[idx])
        label = self.labels[idx]
        
        # Extract frames
        frames = self._extract_frames(video_path)
        
        # Extract audio
        mel = self._extract_audio(video_path)
        
        return frames, mel, label
    
    def _extract_frames(self, video_path: str) -> torch.Tensor:
        """Extract frames from video."""
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total < self.video_len:
            indices = list(range(total))
            indices.extend([total - 1] * (self.video_len - total))
        else:
            indices = np.linspace(0, total - 1, self.video_len, dtype=int)
        
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                if frames:
                    frames.append(frames[-1].copy())
                else:
                    frames.append(np.zeros((self.frame_size, self.frame_size, 3), dtype=np.uint8))
                continue
            
            frame = cv2.resize(frame, (self.frame_size, self.frame_size))
            frames.append(frame)
        
        cap.release()
        
        # To tensor [T, C, H, W]
        tensor = torch.stack([
            torch.from_numpy(f).permute(2, 0, 1).float() / 255.0
            for f in frames[:self.video_len]
        ])
        
        # Normalize
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        tensor = (tensor - mean) / std
        
        return tensor
    
    def _extract_audio(self, video_path: str) -> torch.Tensor:
        """Extract mel spectrogram from video using ffmpeg."""
        import subprocess
        import tempfile
        
        sr = self.config["audio"]["sample_rate"]
        n_mels = self.config["audio"]["n_mels"]
        audio_len = self.audio_len
        
        # mkstemp returns closed-able fd; close it so ffmpeg can write (Windows lock)
        fd, wav_path = tempfile.mkstemp(suffix='.wav')
        os.close(fd)
        
        try:
            # Extract audio with ffmpeg (no shell redirect - Windows compatible)
            subprocess.run(
                ['ffmpeg', '-y', '-v', 'error',
                 '-i', str(video_path), '-vn',
                 '-acodec', 'pcm_s16le', '-ar', str(sr), '-ac', '1',
                 str(wav_path)],
                capture_output=True, timeout=30
            )
            
            # Load wav
            import wave
            with wave.open(wav_path, 'r') as wf:
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
                audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            
            # Pad/truncate
            if len(audio) < audio_len:
                audio = np.pad(audio, (0, audio_len - len(audio)))
            else:
                audio = audio[:audio_len]
            
            # Convert to mel using simple DFT
            audio_tensor = torch.from_numpy(audio).unsqueeze(0)  # [1, audio_len]
            
            # Use torchaudio mel
            import torchaudio
            mel_transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=sr, n_mels=n_mels, n_fft=512, hop_length=512
            )
            mel = mel_transform(audio_tensor)
            mel = torchaudio.transforms.AmplitudeToDB()(mel)
            
            return mel
            
        except Exception as e:
            print(f"Audio extraction failed: {e}")
            time_steps = audio_len // 512
            return torch.zeros(1, n_mels, time_steps)
        finally:
            if os.path.exists(wav_path):
                os.unlink(wav_path)


# =============================================================================
# Step 4: Model
# =============================================================================

class SimpleVideoEncoder(nn.Module):
    """Simple CNN + Transformer for video."""
    
    def __init__(self, config: dict):
        super().__init__()
        dim = config["model"]["video_dim"]
        T = config["video"]["sequence_length"]
        
        # Simple CNN backbone
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, dim, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        
        # Temporal transformer
        self.temporal_pos = nn.Parameter(torch.randn(1, T + 1, dim) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=dim * 2, 
            dropout=0.1, batch_first=True
        )
        self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.norm = nn.LayerNorm(dim)
    
    def forward(self, x):
        B, T, C, H, W = x.shape
        
        # CNN per frame
        x = x.view(B * T, C, H, W)
        x = self.cnn(x)  # [B*T, D, 1, 1]
        x = x.view(B, T, -1)  # [B, T, D]
        
        # Add CLS token
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)  # [B, T+1, D]
        x = x + self.temporal_pos[:, :T+1, :]
        
        # Temporal transformer
        x = self.temporal_transformer(x)
        x = self.norm(x[:, 0, :])  # [B, D]
        
        return x


class SimpleAudioEncoder(nn.Module):
    """Simple CNN + Transformer for audio."""
    
    def __init__(self, config: dict):
        super().__init__()
        dim = config["model"]["audio_dim"]
        n_mels = config["audio"]["n_mels"]
        
        # CNN for spectrogram
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, dim, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        
        self.proj = nn.Linear(dim * 4 * 4, dim)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=dim * 2,
            dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.norm = nn.LayerNorm(dim)
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
    
    def forward(self, x):
        B = x.shape[0]
        
        # CNN
        x = self.cnn(x)  # [B, D, 4, 4]
        x = x.view(B, -1)  # [B, D * 16]
        x = self.proj(x)  # [B, D]
        
        # Add sequence dimension for transformer
        x = x.unsqueeze(1)  # [B, 1, D]
        
        # Add CLS
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)  # [B, 2, D]
        
        # Transformer
        x = self.transformer(x)
        x = self.norm(x[:, 0, :])  # [B, D]
        
        return x


class SimpleMultimodalModel(nn.Module):
    """Simple multimodal model."""
    
    def __init__(self, config: dict):
        super().__init__()
        self.video_enc = SimpleVideoEncoder(config)
        self.audio_enc = SimpleAudioEncoder(config)
        
        v_dim = config["model"]["video_dim"]
        a_dim = config["model"]["audio_dim"]
        h_dim = config["model"]["fusion_dim"]
        n_cls = config["model"]["num_classes"]
        
        self.fusion = nn.Sequential(
            nn.LayerNorm(v_dim + a_dim),
            nn.Linear(v_dim + a_dim, h_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(h_dim, n_cls)
        )

        # Auxiliary video-only head: forces the video encoder to learn
        # discriminative features even when audio carries the easy signal.
        self.video_head = nn.Linear(v_dim, n_cls)
    
    def forward(self, video, audio):
        v_feat = self.video_enc(video)
        a_feat = self.audio_enc(audio)
        logits = self.fusion(torch.cat([v_feat, a_feat], dim=-1))
        return logits

    def forward_with_aux(self, video, audio):
        """Returns (fused_logits, video_only_logits)."""
        v_feat = self.video_enc(video)
        a_feat = self.audio_enc(audio)
        logits = self.fusion(torch.cat([v_feat, a_feat], dim=-1))
        v_logits = self.video_head(v_feat)
        return logits, v_logits


# =============================================================================
# Step 5: Train
# =============================================================================

def train(config: dict, train_dir: str, val_dir: str):
    """Train the model."""
    print("\n" + "="*60)
    print("STEP 3: Training")
    print("="*60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        free = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"VRAM: {free:.1f} GB")
    
    # Datasets
    train_dataset = SimpleDataset(train_dir, config, train=True)
    val_dataset = SimpleDataset(val_dir, config, train=False)

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        print("❌ No data")
        return None

    # Rebalanced sampling: upweight FakeVideo-RealAudio (fake video, real
    # audio) so the video branch sees the hard cases ~4x more often.
    # Filenames carry the combo prefix (see data/organize_fac.py).
    rebalance = os.environ.get("REBALANCE", "0") == "1"
    aux_w = float(os.environ.get("AUX_W", "0.0"))

    if rebalance:
        from torch.utils.data import WeightedRandomSampler
        weights = []
        for f in train_dataset.files:
            name = f.name if hasattr(f, "name") else str(f)
            if "FakeVideo-RealAudio" in name:
                weights.append(4.0)
            else:
                weights.append(1.0)
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
        train_loader = DataLoader(train_dataset, batch_size=config["training"]["batch_size"],
                                 sampler=sampler, num_workers=0)
        n_hard = sum(1 for f in train_dataset.files
                     if "FakeVideo-RealAudio" in (f.name if hasattr(f, "name") else str(f)))
        print(f"Rebalance ON: {n_hard}/{len(weights)} hard-combo files upweighted 4x, aux_w={aux_w}")
    else:
        train_loader = DataLoader(train_dataset, batch_size=config["training"]["batch_size"],
                                 shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=config["training"]["batch_size"],
                           shuffle=False, num_workers=0)
    
    # Model
    model = SimpleMultimodalModel(config).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params:,}")
    
    # Loss
    weights = torch.tensor([1.0, 1.5]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    
    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=config["training"]["lr"])
    
    # Scheduler
    warmup = config["training"]["warmup_epochs"]
    total = config["training"]["epochs"]
    
    def lr_lambda(epoch):
        if epoch < warmup:
            return max(0.1, epoch / warmup)
        progress = (epoch - warmup) / max(1, total - warmup)
        return 0.5 * (1 + np.cos(np.pi * progress))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # AMP
    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp) if use_amp else None
    
    best_val_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    ckpt_path = os.environ.get("SIMPLE_CKPT", "./checkpoints_simple/best_model.pt")
    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
    
    for epoch in range(1, total + 1):
        # Train
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{total}")
        for video, audio, labels in pbar:
            video = video.to(device)
            audio = audio.to(device)
            labels = labels.to(device)
            
            with torch.amp.autocast('cuda', enabled=use_amp):
                if aux_w > 0:
                    logits, v_logits = model.forward_with_aux(video, audio)
                    loss = criterion(logits, labels) + aux_w * criterion(v_logits, labels)
                else:
                    logits = model(video, audio)
                    loss = criterion(logits, labels)
            
            optimizer.zero_grad()
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            
            train_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        train_loss /= max(1, train_total)
        train_acc = train_correct / max(1, train_total) * 100
        
        # Validate
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for video, audio, labels in val_loader:
                video = video.to(device)
                audio = audio.to(device)
                labels = labels.to(device)
                
                with torch.amp.autocast('cuda', enabled=use_amp):
                    logits = model(video, audio)
                    loss = criterion(logits, labels)
                
                val_loss += loss.item() * labels.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        
        val_loss /= max(1, val_total)
        val_acc = val_correct / max(1, val_total) * 100
        
        scheduler.step()
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch {epoch}: Train Loss={train_loss:.4f}, Acc={train_acc:.1f}% | "
              f"Val Loss={val_loss:.4f}, Acc={val_acc:.1f}%")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
            }, ckpt_path)
            print(f"  → Saved best (Val Acc: {val_acc:.1f}%)")
    
    print(f"\n✅ Training complete! Best Val Acc: {best_val_acc:.1f}%")
    return history


# =============================================================================
# Step 6: Evaluate
# =============================================================================

def evaluate(config: dict, val_dir: str, model_path: str):
    """Evaluate model."""
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    
    print("\n" + "="*60)
    print("STEP 4: Evaluation")
    print("="*60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = SimpleMultimodalModel(config).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model.eval()
    
    print(f"Loaded model from epoch {checkpoint['epoch']}")
    
    val_dataset = SimpleDataset(val_dir, config, train=False)
    val_loader = DataLoader(val_dataset, batch_size=config["training"]["batch_size"],
                           shuffle=False, num_workers=0)
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for video, audio, labels in val_loader:
            video = video.to(device)
            audio = audio.to(device)
            
            logits = model(video, audio)
            preds = logits.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())
    
    accuracy = accuracy_score(all_labels, all_preds) * 100
    f1 = f1_score(all_labels, all_preds, average='weighted')
    cm = confusion_matrix(all_labels, all_preds)
    
    print(f"\nResults:")
    print(f"  Accuracy: {accuracy:.1f}%")
    print(f"  F1 Score: {f1:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  {'':>10} {'Pred FAKE':>10} {'Pred REAL':>10}")
    print(f"  {'True FAKE':>10} {cm[0][0]:>10} {cm[0][1]:>10}")
    print(f"  {'True REAL':>10} {cm[1][0]:>10} {cm[1][1]:>10}")
    
    return {'accuracy': accuracy, 'f1': f1}


# =============================================================================
# Main
# =============================================================================

def main():
    print("="*60)
    print("SIMPLIFIED MULTIMODAL DEEPFAKE DETECTION PIPELINE")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    start_time = time.time()
    
    # Check dependencies
    print("\n--- Dependencies ---")
    try:
        import torch
        print(f"  ✓ PyTorch {torch.__version__}")
        if torch.cuda.is_available():
            print(f"  ✓ CUDA: {torch.cuda.get_device_name(0)}")
        else:
            print("  ⚠ CUDA not available (CPU mode)")
    except ImportError:
        print("  ❌ PyTorch not installed")
        return
    
    try:
        import torchaudio
        print(f"  ✓ TorchAudio {torchaudio.__version__}")
    except ImportError:
        print("  ❌ TorchAudio not installed. Run: pip install torchaudio")
        return
    
    try:
        import cv2
        print(f"  ✓ OpenCV {cv2.__version__}")
    except ImportError:
        print("  ❌ OpenCV not installed")
        return
    
    # Step 1: Data source (synthetic by default, or --real-dirs)
    import argparse as _ap
    _parser = _ap.ArgumentParser()
    _parser.add_argument("--train-dir", default=None)
    _parser.add_argument("--val-dir", default=None)
    _parser.add_argument("--epochs", type=int, default=None)
    _parser.add_argument("--ckpt", default="./checkpoints_simple/best_model.pt")
    _parser.add_argument("--rebalance", action="store_true",
                         help="Upweight FakeVideo-RealAudio in training sampler")
    _parser.add_argument("--aux-w", type=float, default=0.0,
                         help="Weight for auxiliary video-only loss (0 = off)")
    _args, _ = _parser.parse_known_args()

    if _args.epochs is not None:
        CONFIG["training"]["epochs"] = _args.epochs
    ckpt_path = _args.ckpt
    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
    os.environ["REBALANCE"] = "1" if _args.rebalance else "0"
    os.environ["AUX_W"] = str(_args.aux_w)

    if _args.train_dir and _args.val_dir:
        train_dir = _args.train_dir
        val_dir = _args.val_dir
        data_dir = _args.train_dir
        print(f"Using provided data: train={train_dir} val={val_dir}")
    else:
        data_dir = "./data/synthetic_simple"
        generate_data(data_dir, NUM_SAMPLES)

        # Step 2: Split
        split_data(data_dir, val_ratio=0.2)

        train_dir = "./data/train"
        val_dir = "./data/val"

    # Step 3: Train (checkpoint path override via env)
    os.environ["SIMPLE_CKPT"] = ckpt_path
    history = train(CONFIG, train_dir, val_dir)
    
    if history is None:
        print("\n❌ Training failed")
        return
    
    # Step 4: Evaluate
    model_path = ckpt_path
    if os.path.exists(model_path):
        results = evaluate(CONFIG, val_dir, model_path)
    else:
        print("❌ No model found")
        results = None
    
    # Summary
    elapsed = time.time() - start_time
    mins = int(elapsed // 60)
    secs = int(elapsed % 60)
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print(f"\nTotal time: {mins}m {secs}s")
    print(f"Data: {NUM_SAMPLES * 2} synthetic videos")
    print(f"Model: Simple CNN + Transformer (from scratch)")
    print(f"Parameters: {CONFIG['model']['video_dim'] * 2} dims")
    
    if results:
        print(f"\nFinal Results:")
        print(f"  Accuracy: {results['accuracy']:.1f}%")
        print(f"  F1 Score: {results['f1']:.4f}")
    
    print(f"\nArtifacts:")
    print(f"  Checkpoint: {model_path}")
    print(f"  Data: {data_dir}")
    
    print("\n" + "="*60)
    print("Next Steps:")
    print("  1. If accuracy > 75% → Pipeline works! ✅")
    print("  2. Download FakeAVCeleb for real data")
    print("  3. Scale to HPC for larger model")
    print("  4. Integrate with Django")
    print("="*60)


if __name__ == "__main__":
    main()
