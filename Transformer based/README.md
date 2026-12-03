# Multimodal Deepfake Detection — Transformer Architecture

**Upgrade from CNN+LSTM → Vision Transformer + Audio Spectrogram Transformer**

---

## 📁 Project Structure

```
Transformer based/
├── configs/
│   ├── default.yaml          # Laptop config (8GB VRAM)
│   └── hpc.yaml              # HPC config (A100-40GB)
├── data/
│   ├── __init__.py
│   ├── dataset.py            # Face extraction, audio extraction, Dataset class
│   └── create_test_data.py   # Synthetic data generator for testing
├── models/
│   ├── __init__.py
│   └── multimodal_model.py   # Video encoder, audio encoder, fusion, full model
├── training/
│   ├── __init__.py
│   └── trainer.py            # Two-stage training, metrics, checkpointing
├── inference/
│   ├── __init__.py
│   └── predict.py            # Single video prediction, batch evaluation
├── ml_app/
│   ├── __init__.py
│   └── views.py              # Django integration
├── main.py                   # Training entry point
├── requirements.txt
└── README.md
```

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     INPUT: Video + Audio                        │
└───────────────────────────┬─────────────────────────────────────┘
                            │
            ┌───────────────┴───────────────┐
            ▼                               ▼
┌───────────────────────┐     ┌───────────────────────┐
│    VIDEO ENCODER      │     │    AUDIO ENCODER      │
│   ViViT (Factorized)  │     │   AST (Spectrogram)   │
│                       │     │                       │
│  Frames: T×3×224×224  │     │  Mel: 1×128×T         │
│  → Patch embed        │     │  → Patch embed        │
│  → Spatial Transformer│     │  → Transformer        │
│  → Temporal CLS pool  │     │  → CLS token          │
│  → 384-dim embedding  │     │  → 384-dim embedding  │
└───────────┬───────────┘     └───────────┬───────────┘
            │                             │
            └───────────────┬─────────────┘
                            ▼
              ┌─────────────────────────────┐
              │      FUSION MODULE          │
              │  Concat(384+384=768)        │
              │  → LayerNorm → MLP(256→2)   │
              │  → Logits [Fake, Real]      │
              └─────────────────────────────┘
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Test Data (for verification)

```bash
python data/create_test_data.py
```

This creates synthetic FAKE/REAL videos in `data/train/` and `data/val/`.

### 3. Train (Laptop — 8GB VRAM)

```bash
python main.py --config configs/default.yaml
```

### 4. Train (HPC — A100-40GB)

```bash
python main.py --config configs/hpc.yaml
```

### 5. Predict on New Video

```bash
python inference/predict.py --mode predict --video path/to/video.pt --model checkpoints/best_model_stage2.pt
```

### 6. Evaluate on Dataset

```bash
python inference/predict.py --mode evaluate --data_dir data/val --model checkpoints/best_model_stage2.pt
```

---

## 📊 Training Strategy

| Stage | What's Frozen | What's Trained | LR | Epochs |
|-------|---------------|----------------|-----|--------|
| 1 | Video + Audio encoders | Fusion MLP only | 1e-3 | 10 |
| 2 | Nothing | All (differential LR) | 1e-5 / 1e-4 | 30 |

**Loss:** Weighted Cross-Entropy (FAKE class weighted 3×)

**Scheduler:** Cosine annealing with linear warmup

**Mixed Precision:** Enabled (AMP) for memory efficiency

---

## 📈 Expected Results

| Model | Modality | Accuracy | AUC |
|-------|----------|----------|-----|
| Old CNN+LSTM (100 frames) | Video only | 93.59% | — |
| **Ours Stage 1** | Video+Audio fused | ~94-95% | ~97% |
| **Ours Stage 2** | Video+Audio fused | ~96-98% | ~99% |

*Results on FakeAVCeleb / Celeb-DF v2 benchmarks*

---

## 🔧 Configuration

### Laptop (8GB VRAM)
- ViT-Tiny (384-dim)
- AST-Small (384-dim)
- Batch size: 4
- Sequence length: 16 frames
- Gradient checkpointing: ON

### HPC (A100-40GB)
- ViT-Base (768-dim)
- AST-Base (768-dim)
- Batch size: 16
- Sequence length: 32 frames
- Gradient checkpointing: OFF

---

## 📋 Data Organization

```
data/
├── train/
│   ├── FAKE/
│   │   ├── video1.mp4
│   │   └── ...
│   └── REAL/
│       ├── video2.mp4
│       └── ...
├── val/
│   ├── FAKE/
│   └── REAL/
└── dataset.csv  # Optional: video_path,label
```

Labels are inferred from directory names (FAKE/REAL).

---

## 🔍 Key Improvements over Old Project

| Feature | Old (CNN+LSTM) | New (Transformer) |
|---------|----------------|-------------------|
| Temporal modeling | LSTM (sequential) | Factorized attention (global) |
| Audio support | ❌ | ✅ AST |
| Face extractor | `face_recognition` (CPU) | MTCNN (GPU) |
| Augmentation | None | Video + Audio |
| Training stages | Single | Two-stage with differential LR |
| Mixed precision | ❌ | ✅ |
| Gradient checkpointing | ❌ | ✅ |
| Metrics | Accuracy | Accuracy, AUC, EER, F1 |

---

## 📚 Recommended Datasets

Since you don't have the original data with audio:

| Dataset | Type | Samples | Link |
|---------|------|---------|------|
| **FakeAVCeleb** | Audio-Visual | 500+ celebs | [GitHub](https://github.com/danmohaha/FakeAVCeleb) |
| **Celeb-DF v2** | Video+Audio | 5,000+ | [GitHub](https://github.com/yuezunli/celeb-deepfakeforensics) |
| **KoDF** | Audio-Visual | 62,000+ | [GitHub](https://github.com/deepbrainai-research/KoDF) |
| **LAV-DF** | Audio-Visual | 36,000+ | [GitHub](https://github.com/controlnet/LAV-DF) |
| **AV-Deepfake1M** | Audio-Visual | 1M+ | [GitHub](https://github.com/ALM-Lab/AV-Deepfake1M) |

---

## 🐛 Troubleshooting

**CUDA Out of Memory:**
- Reduce `batch_size` in config
- Enable `gradient_checkpointing: true`
- Reduce `sequence_length`

**No faces detected:**
- Check video quality
- Try adjusting `min_face_size`
- Ensure face is visible and well-lit

**Audio extraction fails:**
- Install `ffmpeg`: `sudo apt install ffmpeg` or `conda install ffmpeg`
- Check video has audio track: `ffprobe video.mp4`

---

## 📝 Citation

If you use this work in your research:

```bibtex
@misc{multimodal-deepfake-transformer,
  title={Multimodal Deepfake Detection using Transformer Architecture},
  author={Shashank},
  year={2025},
  howpublished={https://github.com/}
}
```

---

## 📄 License

GPL-3.0 (same as original project)
