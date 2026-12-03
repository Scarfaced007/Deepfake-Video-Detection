"""
End-to-End Pipeline: Generate Data → Train → Evaluate
=====================================================
Single script that verifies the entire multimodal Transformer pipeline works.
No internet or pretrained weights required.

Usage:
    python run_pipeline.py

This will:
    1. Generate synthetic audio-visual data (FAKE + REAL videos with audio)
    2. Train the from-scratch multimodal Transformer
    3. Evaluate on validation set
    4. Print results summary
"""

import os
import sys
import time
import subprocess
import shutil
from pathlib import Path
from datetime import datetime

# ── Project root ────────────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).parent
sys.path.insert(0, str(PROJECT_DIR))

# ── Configuration ───────────────────────────────────────────────────────────
NUM_SYNTHETIC_SAMPLES = 50          # Per class (FAKE + REAL)
VAL_RATIO = 0.2
RANDOM_SEED = 42

# Model config (tiny, fits 8GB VRAM)
CONFIG = {
    "model": {
        "video_encoder": {
            "embed_dim": 256,
            "patch_size": 16,
            "spatial_layers": 2,
            "temporal_layers": 1,
            "temporal_max_len": 32,
            "num_heads": 4,
            "ff_dim": 512,
            "dropout": 0.2
        },
        "audio_encoder": {
            "embed_dim": 256,
            "sample_rate": 16000,
            "n_mels": 128,
            "n_fft": 1024,
            "hop_length": 512,
            "patch_size": [16, 16],
            "num_layers": 2,
            "num_heads": 4,
            "ff_dim": 512,
            "max_audio_len": 160000,
            "dropout": 0.2
        },
        "fusion": {
            "hidden_dim": 128,
            "dropout": 0.4,
            "num_classes": 2
        }
    },
    "data": {
        "video": {
            "sequence_length": 8,
            "frame_size": 224,
            "face_extractor": "mtcnn",
            "min_face_size": 40
        },
        "audio": {
            "duration": 5.0,
            "sample_rate": 16000
        },
        "augmentation": {
            "enabled": True,
            "horizontal_flip": 0.5,
            "rotation": 10,
            "color_jitter": 0.2,
            "random_erasing": 0.2,
            "audio_freq_mask": 15,
            "audio_time_mask": 35
        }
    },
    "training": {
        "epochs": 10,
        "lr": 0.001,
        "weight_decay": 0.01,
        "batch_size": 2,
        "warmup_epochs": 2,
        "label_smoothing": 0.1,
        "loss": {
            "type": "weighted_cross_entropy",
            "fake_weight": 1.5,
            "focal_gamma": 2.0
        },
        "gradient_clip": 1.0,
        "mixed_precision": True,
        "gradient_checkpointing": True
    },
    "paths": {
        "checkpoints": "./checkpoints_scratch",
        "logs": "./logs_scratch",
        "data_root": "./data"
    }
}


# =============================================================================
# Step 1: Generate Synthetic Data
# =============================================================================

def generate_synthetic_data(output_dir: str, num_per_class: int = 50):
    """Generate synthetic audio-visual videos for testing."""
    import cv2
    import numpy as np
    import wave
    
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("STEP 1: Generating Synthetic Data")
    print("="*60)
    
    total_generated = 0
    
    for label_name in ["FAKE", "REAL"]:
        label_dir = output / label_name
        label_dir.mkdir(exist_ok=True)
        
        for i in range(num_per_class):
            video_path = label_dir / f"synthetic_{label_name.lower()}_{i:04d}.mp4"
            
            if video_path.exists():
                total_generated += 1
                continue
            
            # Create video
            h, w = 480, 640
            fps = 30
            num_frames = 80  # ~2.6 seconds
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(video_path), fourcc, fps, (w, h))
            
            for f in range(num_frames):
                if label_name == "FAKE":
                    # Inconsistent noise with random face jumps
                    frame = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
                    x = np.random.randint(100, 400)
                    y = np.random.randint(100, 300)
                    color = tuple(np.random.randint(100, 255, 3).tolist())
                    cv2.rectangle(frame, (x, y), (x+150, y+200), color, -1)
                    # Random artifacts
                    cv2.circle(frame, (np.random.randint(0, w), np.random.randint(0, h)),
                             np.random.randint(10, 50), color, -1)
                else:  # REAL
                    # Smooth gradient with consistent face
                    frame = np.zeros((h, w, 3), dtype=np.uint8)
                    for yy in range(h):
                        frame[yy, :, 0] = int(100 + 50 * np.sin(2 * np.pi * yy / h + f * 0.05))
                        frame[yy, :, 1] = int(120 + 40 * np.cos(2 * np.pi * yy / h + f * 0.05))
                        frame[yy, :, 2] = int(140 + 30 * np.sin(4 * np.pi * yy / h + f * 0.05))
                    # Consistent face
                    cv2.rectangle(frame, (250, 150), (400, 350), (200, 180, 160), -1)
                    cv2.circle(frame, (290, 220), 15, (255, 255, 255), -1)
                    cv2.circle(frame, (360, 220), 15, (255, 255, 255), -1)
                    cv2.circle(frame, (290, 220), 5, (0, 0, 0), -1)
                    cv2.circle(frame, (360, 220), 5, (0, 0, 0), -1)
                
                out.write(frame)
            
            out.release()
            
            # Create audio
            wav_path = video_path.with_suffix('.wav')
            duration = 5.0
            sample_rate = 16000
            num_samples_audio = int(sample_rate * duration)
            
            if label_name == "FAKE":  # Inconsistent audio
                t = np.linspace(0, duration, num_samples_audio)
                audio = np.sin(2 * np.pi * 440 * t) * 0.3
                for j in range(0, len(audio), sample_rate):
                    freq = np.random.choice([220, 440, 880, 1760])
                    end = min(j + sample_rate, len(audio))
                    audio[j:end] = np.sin(2 * np.pi * freq * t[j:end]) * 0.3
            else:  # REAL - consistent audio
                t = np.linspace(0, duration, num_samples_audio)
                audio = np.sin(2 * np.pi * 440 * t) * 0.3
            
            audio = (audio * 32767).astype(np.int16)
            
            with wave.open(str(wav_path), 'w') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(audio.tobytes())
            
            # Combine with ffmpeg
            final_path = video_path.with_name(video_path.stem + '_av.mp4')
            cmd = f'ffmpeg -y -i {video_path} -i {wav_path} -c:v copy -c:a aac {final_path} 2>/dev/null'
            result = subprocess.run(cmd, shell=True, capture_output=True)
            
            if result.returncode == 0:
                video_path.unlink()
                wav_path.unlink()
                final_path.rename(video_path)
            
            total_generated += 1
            if (i + 1) % 10 == 0:
                print(f"  Generated {i+1}/{num_per_class} {label_name} videos")
    
    print(f"\n✅ Generated {total_generated} synthetic videos")
    print(f"   Location: {output}")
    return total_generated


# =============================================================================
# Step 2: Split into Train/Val
# =============================================================================

def split_train_val(data_dir: str, val_ratio: float = 0.2):
    """Split data into train and validation sets."""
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
        train_videos = videos[:split_idx]
        val_videos = videos[split_idx:]
        
        for split_name, split_videos in [("train", train_videos), ("val", val_videos)]:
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
    
    return True


# =============================================================================
# Step 3: Train Model
# =============================================================================

def train_model(config: dict, train_dir: str, val_dir: str):
    """Train the from-scratch multimodal model."""
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    
    print("\n" + "="*60)
    print("STEP 3: Training Model")
    print("="*60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_mem / 1e9
        print(f"VRAM: {vram:.1f} GB")
    
    # Create model
    from models.from_scratch import MultimodalDeepfakeDetectorFromScratch
    model = MultimodalDeepfakeDetectorFromScratch(config).to(device)
    
    params = model.count_parameters()
    print(f"\nModel parameters: {params['total']:,}")
    
    # Create datasets
    from data.dataset import create_dataset_from_directory, get_dataloader
    
    train_dataset = create_dataset_from_directory(train_dir, config, train=True)
    val_dataset = create_dataset_from_directory(val_dir, config, train=False)
    
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        print("❌ No data found for training/validation")
        return None
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config["training"]["batch_size"],
        shuffle=True, 
        num_workers=2,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    print(f"\nTrain batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Loss function
    weights = torch.tensor([1.0, config["training"]["loss"]["fake_weight"]]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=config["training"]["label_smoothing"])
    
    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"]
    )
    
    # Scheduler
    warmup = config["training"]["warmup_epochs"]
    total = config["training"]["epochs"]
    
    def lr_lambda(epoch):
        if epoch < warmup:
            return max(0.01, epoch / warmup)
        progress = (epoch - warmup) / max(1, total - warmup)
        return 0.5 * (1 + np.cos(np.pi * progress))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # AMP
    use_amp = config["training"].get("mixed_precision", True) and torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    
    # Training loop
    best_val_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    os.makedirs(config["paths"]["checkpoints"], exist_ok=True)
    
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
            
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(video, audio)
                loss = criterion(logits, labels)
            
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            
            if config["training"].get("gradient_clip", 0) > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), config["training"]["gradient_clip"])
            
            scaler.step(optimizer)
            scaler.update()
            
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
                
                with torch.cuda.amp.autocast(enabled=use_amp):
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
        
        print(f"Epoch {epoch}/{total}: "
              f"Train Loss={train_loss:.4f}, Acc={train_acc:.1f}% | "
              f"Val Loss={val_loss:.4f}, Acc={val_acc:.1f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'config': config
            }
            torch.save(checkpoint, os.path.join(config["paths"]["checkpoints"], "best_model.pt"))
            print(f"  → Saved best model (Val Acc: {val_acc:.1f}%)")
    
    print(f"\n✅ Training complete! Best Val Acc: {best_val_acc:.1f}%")
    return history


# =============================================================================
# Step 4: Evaluate
# =============================================================================

def evaluate_model(config: dict, val_dir: str, model_path: str):
    """Evaluate the trained model."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    
    print("\n" + "="*60)
    print("STEP 4: Evaluation")
    print("="*60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    from models.from_scratch import MultimodalDeepfakeDetectorFromScratch
    model = MultimodalDeepfakeDetectorFromScratch(config).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Loaded model from epoch {checkpoint['epoch']} (Val Acc: {checkpoint['val_acc']:.1f}%)")
    
    # Create dataset
    from data.dataset import create_dataset_from_directory
    
    val_dataset = create_dataset_from_directory(val_dir, config, train=False)
    val_loader = DataLoader(val_dataset, batch_size=config["training"]["batch_size"], 
                           shuffle=False, num_workers=2)
    
    # Evaluate
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for video, audio, labels in val_loader:
            video = video.to(device)
            audio = audio.to(device)
            
            logits = model(video, audio)
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())
            all_probs.extend(probs[:, 1].cpu().numpy().tolist())
    
    # Metrics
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
    
    return {
        'accuracy': accuracy,
        'f1_score': f1,
        'confusion_matrix': cm.tolist()
    }


# =============================================================================
# Main Pipeline
# =============================================================================

def main():
    import numpy as np
    
    print("="*60)
    print("MULTIMODAL DEEPFAKE DETECTION - END-TO-END PIPELINE")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    start_time = time.time()
    
    # Check dependencies
    print("\n--- Checking Dependencies ---")
    try:
        import torch
        print(f"  ✓ PyTorch {torch.__version__}")
        if torch.cuda.is_available():
            print(f"  ✓ CUDA: {torch.cuda.get_device_name(0)}")
        else:
            print("  ⚠ CUDA not available (will use CPU)")
    except ImportError:
        print("  ❌ PyTorch not installed. Run: pip install torch torchvision torchaudio")
        return
    
    try:
        import cv2
        print(f"  ✓ OpenCV {cv2.__version__}")
    except ImportError:
        print("  ❌ OpenCV not installed. Run: pip install opencv-python")
        return
    
    try:
        import numpy as np
        print(f"  ✓ NumPy {np.__version__}")
    except ImportError:
        print("  ❌ NumPy not installed")
        return
    
    # Step 1: Generate data
    data_dir = "./data/synthetic"
    generate_synthetic_data(data_dir, NUM_SYNTHETIC_SAMPLES)
    
    # Step 2: Split
    split_train_val(data_dir, VAL_RATIO)
    
    train_dir = "./data/train"
    val_dir = "./data/val"
    
    # Step 3: Train
    history = train_model(CONFIG, train_dir, val_dir)
    
    if history is None:
        print("\n❌ Training failed")
        return
    
    # Step 4: Evaluate
    model_path = "./checkpoints_scratch/best_model.pt"
    if os.path.exists(model_path):
        results = evaluate_model(CONFIG, val_dir, model_path)
    else:
        print("❌ No model checkpoint found")
        results = None
    
    # Summary
    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print(f"\nTotal time: {minutes}m {seconds}s")
    print(f"Data: {NUM_SYNTHETIC_SAMPLES * 2} synthetic videos")
    print(f"Model: From-scratch multimodal Transformer")
    print(f"Parameters: {CONFIG['model']['video_encoder']['embed_dim'] * 2} dims (video+audio)")
    
    if results:
        print(f"\nFinal Results:")
        print(f"  Accuracy: {results['accuracy']:.1f}%")
        print(f"  F1 Score: {results['f1_score']:.4f}")
    
    print(f"\nArtifacts:")
    print(f"  Checkpoint: {model_path}")
    print(f"  Data: {data_dir}")
    print(f"  Logs: {CONFIG['paths']['logs']}")
    
    print("\n" + "="*60)
    print("Next Steps:")
    print("  1. If accuracy > 80% → Pipeline works! ✅")
    print("  2. Download real data (FakeAVCeleb) for better results")
    print("  3. Scale to HPC for base model training")
    print("  4. Integrate with Django app")
    print("="*60)


if __name__ == "__main__":
    main()
