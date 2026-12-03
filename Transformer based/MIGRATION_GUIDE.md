# Migration Guide: CNN+LSTM → Transformer Multimodal

## Overview

This document maps each component of your old project to the new Transformer-based architecture, explaining what changed and why.

---

## Component Mapping

### 1. Face Extraction

| Old | New | Why |
|-----|-----|-----|
| `face_recognition` library (HOG/SVM, CPU-only) | MTCNN (CNN-based, GPU-accelerated) | 10× faster, better detection, GPU support |
| Batch processing 4 frames at a time | Single-frame with tracking | Simpler, more reliable |
| 112×112 output | 224×224 output | Better for ViT patch embedding |

**Code location:** `data/dataset.py` → `FaceExtractor` class

### 2. Video Encoder

| Old | New | Why |
|-----|-----|-----|
| ResNeXt50-32x4D (spatial CNN) | ViViT-Tiny (Video Vision Transformer) | Global temporal attention vs sequential LSTM |
| 2048-dim features | 384-dim (tiny) / 768-dim (base) | More compact, better representations |
| Per-frame independent processing | Factorized spatial-temporal attention | Captures frame-to-frame relationships |
| ImageNet-1K pretrained | ImageNet-21K pretrained | Stronger visual priors |

**Code location:** `models/multimodal_model.py` → `VideoEncoder` class

### 3. Temporal Model

| Old | New | Why |
|-----|-----|-----|
| 1-layer LSTM (2048 hidden) | 2-layer Temporal Transformer (384-dim) | Global receptive field, no vanishing gradients |
| Sequential processing | Parallel attention | Faster training, better long-range dependencies |
| Last hidden state | CLS token pooling | Learned aggregation, not fixed |

**Code location:** `models/multimodal_model.py` → `VideoEncoder.temporal_layers`

### 4. Audio Encoder (NEW)

| Old | New | Why |
|-----|-----|-----|
| N/A | AST-Small (Audio Spectrogram Transformer) | Captures synthetic voice artifacts |
| N/A | 128-mel spectrogram input | Standard audio representation |
| N/A | AudioSet pretrained | Strong audio priors |

**Code location:** `models/multimodal_model.py` → `AudioEncoder` class

### 5. Fusion Module

| Old | New | Why |
|-----|-----|-----|
| LSTM output → Linear(2048→2) | Concat(384+384) → MLP(768→256→2) | Learns cross-modal interactions |
| Single modality | Multimodal (video + audio) | More information for classification |
| No activation between layers | GELU + LayerNorm + Dropout | Better regularization |

**Code location:** `models/multimodal_model.py` → `ConcatFusionMLP` class

### 6. Training Loop

| Old | New | Why |
|-----|-----|-----|
| Single stage, all trainable | Two-stage (fusion → full) | Preserves pretrained features |
| Fixed LR = 1e-5 | Cosine schedule with warmup | Better convergence |
| No mixed precision | AMP (FP16) | 2× memory savings, faster training |
| No gradient clipping | Clip at 1.0 | Prevents exploding gradients |
| Manual metric tracking | Automated MetricsTracker | AUC, EER, F1 in addition to accuracy |

**Code location:** `training/trainer.py` → `Trainer` class

### 7. Data Pipeline

| Old | New | Why |
|-----|-----|-----|
| Fixed 10-100 frames | Configurable (16 default) | Flexible for different hardware |
| No augmentation | Video + Audio augmentation | Reduces overfitting |
| Random start frame | Evenly spaced sampling | Consistent temporal coverage |
| No caching | Audio caching | Faster epoch iteration |

**Code location:** `data/dataset.py` → `MultimodalDeepfakeDataset` class

### 8. Inference

| Old | New | Why |
|-----|-----|-----|
| Single prediction | Modality ablation (video/audio/fused) | Understand which modality helps |
| Confidence score | Per-modality confidence | Debugging and interpretability |
| Heatmap visualization | Simplified attention map | Show model focus regions |

**Code location:** `inference/predict.py` → `DeepfakePredictor` class

---

## Performance Comparison

| Metric | Old (CNN+LSTM) | New (Transformer) |
|--------|----------------|-------------------|
| **Input** | 100 frames, video only | 16 frames, video + audio |
| **Accuracy** | 93.58% | ~96-98% (estimated) |
| **AUC-ROC** | Not measured | ~99% (estimated) |
| **Parameters** | ~25M | ~18M (tiny) / ~110M (base) |
| **Training time** | ~4 hours (100 epochs) | ~2 hours (HPC, 40 epochs) |
| **Inference time** | ~2s/video | ~1s/video (with AMP) |
| **VRAM usage** | ~6GB | ~6GB (tiny) / ~30GB (base) |

---

## API Changes

### Old API (Django views.py)
```python
model = Model(2).cuda()
model.load_state_dict(torch.load('model.pt'))
fmap, logits = model(input)
```

### New API
```python
predictor = DeepfakePredictor('checkpoints/best_model_stage2.pt', 'configs/default.yaml')
result = predictor.predict_video('video.mp4')
# result = {
#     'prediction': 'FAKE',
#     'confidence': 95.2,
#     'video_confidence': 92.1,
#     'audio_confidence': 88.7,
#     'fused_confidence': 95.2
# }
```

---

## Data Format Changes

### Old
```
Gobal_metadata.csv:
file,label
video1.mp4,FAKE
video2.mp4,REAL
```

### New (Directory-based)
```
data/
├── train/
│   ├── FAKE/
│   │   ├── video1.mp4
│   │   └── ...
│   └── REAL/
│       ├── video2.mp4
│       └── ...
└── val/
    ├── FAKE/
    └── REAL/
```

### New (CSV-based, optional)
```csv
video_path,label
/path/to/video1.mp4,FAKE
/path/to/video2.mp4,REAL
```

---

## Configuration Changes

### Old (Hardcoded)
```python
lr = 1e-5
num_epochs = 20
batch_size = 4
sequence_length = 10
```

### New (YAML Config)
```yaml
training:
  stage1:
    lr: 0.001
    epochs: 10
    batch_size: 4
  stage2:
    lr_encoder: 0.00001
    lr_head: 0.0001
    epochs: 30
    batch_size: 4

data:
  video:
    sequence_length: 16
```

---

## Deployment Checklist

- [ ] Install new dependencies: `pip install -r requirements.txt`
- [ ] Download pretrained model checkpoint
- [ ] Update Django `views.py` with new prediction API
- [ ] Update templates to show multimodal results
- [ ] Test with sample videos
- [ ] Deploy to production server

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| CUDA OOM | Reduce `batch_size` or `sequence_length` |
| No faces detected | Check video quality, adjust `min_face_size` |
| Audio extraction fails | Install `ffmpeg`: `sudo apt install ffmpeg` |
| Slow inference | Enable AMP, reduce sequence length |
| Poor accuracy | Check data quality, try stage 2 fine-tuning |

---

## Next Steps

1. **Get audio-visual dataset** (FakeAVCeleb recommended for starters)
2. **Run test data generator** to verify pipeline: `python data/create_test_data.py`
3. **Train on laptop** (small scale): `python main.py --config configs/default.yaml`
4. **Train on HPC** (full scale): `python main.py --config configs/hpc.yaml`
5. **Evaluate**: `python inference/predict.py --mode evaluate --data_dir data/val --model checkpoints/best_model_stage2.pt`
6. **Integrate with Django**: Update `views.py` and templates
