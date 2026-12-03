"""
Setup script for Multimodal Deepfake Detection project.

This script:
1. Checks system requirements
2. Installs dependencies
3. Creates necessary directories
4. Runs a quick sanity check
"""

import os
import sys
import subprocess
from pathlib import Path


def check_python_version():
    """Check Python version >= 3.8."""
    version = sys.version_info
    if version < (3, 8):
        print(f"❌ Python 3.8+ required, found {version.major}.{version.minor}")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro}")
    return True


def check_cuda():
    """Check CUDA availability."""
    try:
        import torch
        if torch.cuda.is_available():
            device = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_mem / 1e9
            print(f"✅ CUDA available: {device} ({vram:.1f} GB)")
            return True
        else:
            print("⚠️  CUDA not available, will use CPU (slow)")
            return False
    except ImportError:
        print("⚠️  PyTorch not installed yet")
        return False


def check_ffmpeg():
    """Check ffmpeg installation."""
    try:
        result = subprocess.run(['ffmpeg', '-version'], capture_output=True, timeout=5)
        if result.returncode == 0:
            version = result.stdout.decode().split('\n')[0]
            print(f"✅ ffmpeg: {version[:50]}...")
            return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    print("❌ ffmpeg not found. Install with: sudo apt install ffmpeg")
    return False


def install_dependencies():
    """Install Python dependencies."""
    print("\n📦 Installing dependencies...")
    
    req_file = Path(__file__).parent / "requirements.txt"
    if not req_file.exists():
        print("❌ requirements.txt not found")
        return False
    
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(req_file)],
        capture_output=True
    )
    
    if result.returncode == 0:
        print("✅ Dependencies installed")
        return True
    else:
        print(f"❌ Installation failed: {result.stderr.decode()[:200]}")
        return False


def create_directories():
    """Create project directories."""
    print("\n📁 Creating directories...")
    
    dirs = [
        "data/train/FAKE",
        "data/train/REAL",
        "data/val/FAKE",
        "data/val/REAL",
        "checkpoints",
        "logs",
        "uploaded_videos",
        "uploaded_images",
    ]
    
    base = Path(__file__).parent
    for d in dirs:
        (base / d).mkdir(parents=True, exist_ok=True)
        print(f"  ✓ {d}")
    
    return True


def verify_imports():
    """Verify all required packages can be imported."""
    print("\n🔍 Verifying imports...")
    
    packages = [
        ("torch", "PyTorch"),
        ("torchvision", "TorchVision"),
        ("torchaudio", "TorchAudio"),
        ("cv2", "OpenCV"),
        ("numpy", "NumPy"),
        ("sklearn", "Scikit-learn"),
        ("yaml", "PyYAML"),
        ("tqdm", "tqdm"),
        ("einops", "Einops"),
        ("timm", "Timm"),
    ]
    
    all_ok = True
    for pkg, name in packages:
        try:
            __import__(pkg)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ❌ {name} - MISSING")
            all_ok = False
    
    # Optional packages
    try:
        from facenet_pytorch import MTCNN
        print("  ✓ facenet-pytorch")
    except ImportError:
        print("  ⚠️  facenet-pytorch (optional, for face extraction)")
    
    return all_ok


def run_sanity_check():
    """Run a quick sanity check on the model."""
    print("\n🧪 Running sanity check...")
    
    try:
        import yaml
        import torch
        
        # Load config
        with open("configs/default.yaml") as f:
            config = yaml.safe_load(f)
        
        # Create model
        from models.multimodal_model import create_model
        model = create_model(config)
        
        # Test forward pass
        B, T = 1, 4
        video = torch.randn(B, T, 3, 224, 224)
        audio = torch.randn(B, 1, 128, 100)
        
        with torch.no_grad():
            output = model(video, audio)
        
        assert output.shape == (B, 2), f"Expected shape ({B}, 2), got {output.shape}"
        
        print(f"  ✓ Model forward pass: input {video.shape} → output {output.shape}")
        print("✅ Sanity check passed!")
        return True
        
    except Exception as e:
        print(f"  ❌ Sanity check failed: {e}")
        return False


def main():
    print("="*60)
    print("Multimodal Deepfake Detection - Setup")
    print("="*60)
    
    # Change to project directory
    os.chdir(Path(__file__).parent)
    
    # Run checks
    checks = [
        ("Python Version", check_python_version),
        ("CUDA", check_cuda),
        ("ffmpeg", check_ffmpeg),
    ]
    
    results = {}
    for name, check_fn in checks:
        print(f"\n--- {name} ---")
        results[name] = check_fn()
    
    # Install dependencies
    print("\n--- Dependencies ---")
    if not install_dependencies():
        print("\n⚠️  Some dependencies may have failed. Check errors above.")
    
    # Create directories
    create_directories()
    
    # Verify imports
    print("\n--- Import Verification ---")
    verify_imports()
    
    # Run sanity check
    run_sanity_check()
    
    # Summary
    print("\n" + "="*60)
    print("Setup Complete!")
    print("="*60)
    print("\nNext steps:")
    print("  1. Add your dataset to data/train/ and data/val/")
    print("  2. Or generate test data: python data/create_test_data.py")
    print("  3. Train: python main.py --config configs/default.yaml")
    print("  4. Predict: python inference/predict.py --mode predict --video <path> --model <checkpoint>")
    print("\nFor HPC training:")
    print("  python main.py --config configs/hpc.yaml")


if __name__ == "__main__":
    main()
