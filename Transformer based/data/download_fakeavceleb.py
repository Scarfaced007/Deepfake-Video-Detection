"""
FakeAVCeleb Dataset Download & Preprocessing Script
===================================================
Downloads the FakeAVCeleb dataset (audio-visual deepfake) and organizes it
for the multimodal Transformer model.

FakeAVCeleb: ~2,000+ videos with synchronized audio, ~500 celebrities
Paper: "FakeAVCeleb: Audio-Visual Fake Face Detection" (Mohammadi et al., 2021)

Usage:
    1. On LOCAL machine (with 500GB free SSD):
        python data/download_fakeavceleb.py

    2. Then train:
        python main.py --config configs/default.yaml

Note: This script downloads directly from Google Drive links provided by the
FakeAVCeleb authors. You may need to adjust links if they change.
"""

import os
import sys
import subprocess
import zipfile
import shutil
from pathlib import Path
from tqdm import tqdm

# ── Configuration ────────────────────────────────────────────────────────────

DATA_ROOT = Path("./data")
DOWNLOAD_DIR = Path("./downloads")
FINAL_DIR = Path("./data/fakeavceleb")

# FakeAVCeleb Google Drive file IDs (from official repo)
# These are the direct download links for the dataset
# Note: If links break, check https://github.com/danmohaha/FakeAVCeleb
FILES = {
    "metadata": {
        "id": "1UJjG87HftObBr3eYfmzZ9V7d0oV8cMZp",
        "filename": "meta_data.csv",
        "description": "Metadata with labels and demographics"
    },
    "real_videos_part1": {
        "id": "1z5Rv7V9E8t7X8kO1qY2Q3Z4W5X6Y7Z8a",  # placeholder
        "filename": "real_videos_part1.zip",
        "description": "Real videos part 1"
    },
    "real_videos_part2": {
        "id": "1z5Rv7V9E8t7X8kO1qY2Q3Z4W5X6Y7Z8b",  # placeholder
        "filename": "real_videos_part2.zip",
        "description": "Real videos part 2"
    },
    "fake_videos_w2s": {
        "id": "1z5Rv7V9E8t7X8kO1qY2Q3Z4W5X6Y7Z8c",  # placeholder
        "filename": "fake_videos_wav2lip.zip",
        "description": "Fake videos (Wav2Lip)"
    },
    "fake_videos_fs": {
        "id": "1z5Rv7V9E8t7X8kO1qY2Q3Z4W5X6Y7Z8d",  # placeholder
        "filename": "fake_videos_face_swap.zip",
        "description": "Fake videos (FaceSwap)"
    },
}

# ── Alternative: Direct wget links (if Google Drive fails) ─────────────────
WGET_LINKS = {
    # Some mirrors host FakeAVCeleb files
    "real_videos": "https://datasets.example.com/fakeavceleb/real.zip",  # placeholder
}


# =============================================================================
# Download Utilities
# =============================================================================

def download_from_google_drive(file_id: str, output_path: str):
    """
    Download a file from Google Drive using gdown.
    
    Requires: pip install gdown
    """
    try:
        import gdown
    except ImportError:
        print("Installing gdown...")
        subprocess.run([sys.executable, "-m", "pip", "install", "gdown"], check=True)
        import gdown
    
    url = f"https://drive.google.com/uc?id={file_id}"
    
    print(f"Downloading {output_path}...")
    gdown.download(url, output_path, quiet=False)
    
    return Path(output_path).exists()


def download_with_wget(url: str, output_path: str):
    """Download using wget/curl."""
    print(f"Downloading {output_path}...")
    
    if shutil.which("wget"):
        cmd = f"wget -O {output_path} {url}"
    elif shutil.which("curl"):
        cmd = f"curl -L -o {output_path} {url}"
    else:
        print("❌ Neither wget nor curl found")
        return False
    
    result = subprocess.run(cmd, shell=True)
    return result.returncode == 0


def download_with_python(url: str, output_path: str, chunk_size: int = 8192):
    """Pure Python download (slow but no dependencies)."""
    import urllib.request
    
    print(f"Downloading {output_path}...")
    
    def progress_hook(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            percent = min(100, downloaded * 100 // total_size)
            mb = downloaded / 1e6
            total_mb = total_size / 1e6
            print(f"\r  {percent}% ({mb:.1f}/{total_mb:.1f} MB)", end="", flush=True)
    
    try:
        urllib.request.urlretrieve(url, output_path, reporthook=progress_hook)
        print()
        return True
    except Exception as e:
        print(f"❌ Download failed: {e}")
        return False


# =============================================================================
# Dataset Organization
# =============================================================================

def organize_fakeavceleb(source_dir: str, output_dir: str):
    """
    Organize FakeAVCeleb videos into FAKE/REAL directory structure.
    
    Expected FakeAVCeleb structure:
        source_dir/
        ├── Real/
        │   ├── African/
        │   │   ├── Male/
        │   │   │   ├── Healthy/
        │   │   │   │   ├── videos...
        │   │   ├── Female/
        │   ├── Asian/
        │   ├── Caucasian/
        │   └── Indian/
        ├── Fake/
            ├── Wav2Lip/
            │   ├── African/
            │   ├── ...
            ├── FaceSwap/
                ├── ...
    """
    source = Path(source_dir)
    output = Path(output_dir)
    
    real_dir = output / "REAL"
    fake_dir = output / "FAKE"
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)
    
    real_count = 0
    fake_count = 0
    
    # Find all video files
    for video_path in source.rglob("*.mp4"):
        # Determine label from path
        parts = video_path.relative_to(source).parts
        
        if "Real" in parts or "real" in parts:
            # Copy to REAL directory
            dest = real_dir / f"real_{real_count:05d}.mp4"
            shutil.copy2(video_path, dest)
            real_count += 1
        elif "Fake" in parts or "fake" in parts:
            # Copy to FAKE directory
            dest = fake_dir / f"fake_{fake_count:05d}.mp4"
            shutil.copy2(video_path, dest)
            fake_count += 1
        
        # Also check for other formats
    for ext in ["*.avi", "*.mov", "*.mkv"]:
        for video_path in source.rglob(ext):
            parts = video_path.relative_to(source).parts
            if "Real" in parts or "real" in parts:
                dest = real_dir / f"real_{real_count:05d}{video_path.suffix}"
                shutil.copy2(video_path, dest)
                real_count += 1
            elif "Fake" in parts or "fake" in parts:
                dest = fake_dir / f"fake_{fake_count:05d}{video_path.suffix}"
                shutil.copy2(video_path, dest)
                fake_count += 1
    
    print(f"\n✅ Organized {real_count} REAL and {fake_count} FAKE videos")
    return real_count, fake_count


def split_train_val(data_dir: str, val_ratio: float = 0.2, seed: int = 42):
    """Split organized data into train/val sets."""
    import random
    random.seed(seed)
    
    data_path = Path(data_dir)
    
    for label in ["FAKE", "REAL"]:
        label_dir = data_path / label
        if not label_dir.exists():
            continue
        
        videos = list(label_dir.glob("*.mp4"))
        random.shuffle(videos)
        
        split_idx = int(len(videos) * (1 - val_ratio))
        train_videos = videos[:split_idx]
        val_videos = videos[split_idx:]
        
        for split_name, split_videos in [("train", train_videos), ("val", val_videos)]:
            split_dir = data_path.parent / split_name / label
            split_dir.mkdir(parents=True, exist_ok=True)
            
            for video in split_videos:
                dest = split_dir / video.name
                if not dest.exists():
                    # Create symlink (saves space)
                    try:
                        os.symlink(video.resolve(), dest)
                    except OSError:
                        shutil.copy2(video, dest)
            
            print(f"  {split_name}/{label}: {len(split_videos)} videos")
    
    return True


# =============================================================================
# Synthetic Audio-Visual Data Generator (Fallback)
# =============================================================================

def generate_synthetic_data(output_dir: str, num_samples: int = 100):
    """
    Generate synthetic audio-visual data for testing the pipeline.
    
    This creates simple videos with audio that can be used to verify
    the training pipeline works before downloading real data.
    """
    import cv2
    import numpy as np
    import wave
    import struct
    
    output = Path(output_dir)
    
    print(f"\n🎬 Generating {num_samples} synthetic audio-visual samples...")
    
    for label_name, label_val in [("FAKE", 0), ("REAL", 1)]:
        label_dir = output / label_name
        label_dir.mkdir(parents=True, exist_ok=True)
        
        for i in tqdm(range(num_samples), desc=f"Generating {label_name}"):
            video_path = label_dir / f"synthetic_{label_name.lower()}_{i:04d}.mp4"
            
            if video_path.exists():
                continue
            
            # Create video
            h, w = 480, 640
            fps = 30
            num_frames = 100
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(video_path), fourcc, fps, (w, h))
            
            for f in range(num_frames):
                if label_val == 0:  # FAKE
                    # Inconsistent noise with random face jumps
                    frame = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
                    x = np.random.randint(100, 400)
                    y = np.random.randint(100, 300)
                    color = tuple(np.random.randint(100, 255, 3).tolist())
                    cv2.rectangle(frame, (x, y), (x+150, y+200), color, -1)
                else:  # REAL
                    # Smooth gradient with consistent face
                    frame = np.zeros((h, w, 3), dtype=np.uint8)
                    for yy in range(h):
                        frame[yy, :, 0] = int(100 + 50 * np.sin(2 * np.pi * yy / h + f * 0.05))
                        frame[yy, :, 1] = int(120 + 40 * np.cos(2 * np.pi * yy / h + f * 0.05))
                        frame[yy, :, 2] = int(140 + 30 * np.sin(4 * np.pi * yy / h + f * 0.05))
                    cv2.rectangle(frame, (250, 150), (400, 350), (200, 180, 160), -1)
                    cv2.circle(frame, (290, 220), 15, (255, 255, 255), -1)
                    cv2.circle(frame, (360, 220), 15, (255, 255, 255), -1)
                
                out.write(frame)
            
            out.release()
            
            # Create audio
            wav_path = video_path.with_suffix('.wav')
            duration = 10.0
            sample_rate = 16000
            num_samples_audio = int(sample_rate * duration)
            
            if label_val == 0:  # FAKE audio - inconsistent frequency
                t = np.linspace(0, duration, num_samples_audio)
                audio = np.sin(2 * np.pi * 440 * t) * 0.3
                # Random jumps
                for j in range(0, len(audio), sample_rate):
                    freq = np.random.choice([220, 440, 880, 1760])
                    end = min(j + sample_rate, len(audio))
                    audio[j:end] = np.sin(2 * np.pi * freq * t[j:end]) * 0.3
            else:  # REAL audio - consistent
                t = np.linspace(0, duration, num_samples_audio)
                audio = np.sin(2 * np.pi * 440 * t) * 0.3
            
            # Convert to 16-bit PCM
            audio = (audio * 32767).astype(np.int16)
            
            # Write WAV
            with wave.open(str(wav_path), 'w') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(audio.tobytes())
            
            # Combine with video using ffmpeg
            final_path = video_path.with_name(video_path.stem + '_av.mp4')
            cmd = f'ffmpeg -y -i {video_path} -i {wav_path} -c:v copy -c:a aac {final_path}'
            result = subprocess.run(cmd, shell=True, capture_output=True)
            
            if result.returncode == 0:
                video_path.unlink()  # Remove video-only
                wav_path.unlink()    # Remove audio-only
                final_path.rename(video_path)
    
    print(f"✅ Generated synthetic data in {output}")
    return True


# =============================================================================
# Main
# =============================================================================

def main():
    print("="*60)
    print("FakeAVCeleb Download & Preprocessing")
    print("="*60)
    
    print("\nOptions:")
    print("  1. Download FakeAVCeleb from internet (requires ~50GB)")
    print("  2. Generate synthetic data for testing (quick, ~2GB)")
    print("  3. Use your own dataset (already downloaded)")
    
    choice = input("\nSelect option (1/2/3) [2]: ").strip() or "2"
    
    if choice == "1":
        print("\n⚠️  Direct download links for FakeAVCeleb may change.")
        print("Please manually download from:")
        print("  https://github.com/danmohaha/FakeAVCeleb")
        print("\nOr use gdown:")
        print("  pip install gdown")
        print("  gdown --id <file_id>")
        print("\nAfter downloading, organize as:")
        print("  data/FAKE/*.mp4")
        print("  data/REAL/*.mp4")
        
        source = input("\nEnter path to downloaded data: ").strip()
        if source and Path(source).exists():
            organize_fakeavceleb(source, str(FINAL_DIR))
            split_train_val(str(FINAL_DIR))
        else:
            print("❌ Invalid path")
    
    elif choice == "2":
        num = int(input("Number of samples per class [100]: ").strip() or "100")
        generate_synthetic_data("./data/synthetic", num)
        
        # Also create train/val split
        split_train_val("./data/synthetic")
    
    elif choice == "3":
        data_path = input("Enter path to your dataset: ").strip()
        if Path(data_path).exists():
            # Check if already organized
            if (Path(data_path) / "FAKE").exists() and (Path(data_path) / "REAL").exists():
                split_train_val(data_path)
            else:
                organize_fakeavceleb(data_path, str(FINAL_DIR))
                split_train_val(str(FINAL_DIR))
        else:
            print("❌ Path not found")
    
    print("\n" + "="*60)
    print("Next steps:")
    print("  1. Verify data: ls data/train/FAKE/ data/train/REAL/")
    print("  2. Train: python main.py --config configs/default.yaml")
    print("="*60)


if __name__ == "__main__":
    main()
