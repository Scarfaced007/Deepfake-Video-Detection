"""
Multimodal Deepfake Detection - Training from Scratch (No Pretrained Models)

This module provides a lightweight implementation that requires NO pretrained weights.
Built entirely from basic PyTorch components — no timm, no transformers, no HuggingFace.

Why this approach:
- No internet/download dependency during training
- Smaller codebase, easier to understand
- Proves the architecture works without "borrowed" knowledge
- Still leverages multimodal fusion (the core innovation)
"""

import math
from typing import Optional, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


# =============================================================================
# Positional Encoding
# =============================================================================

class SinusoidalPositionEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


# =============================================================================
# Patch Embedding (Conv2d-based)
# =============================================================================

class VideoPatchEmbedding(nn.Module):
    """
    Convert video frames to patches using Conv2d.
    Input: [B, T, C, H, W] -> Output: [B, T, N+1, D]
    """
    
    def __init__(self, img_size: int = 224, patch_size: int = 16,
                 in_channels: int = 3, embed_dim: int = 256):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        
        # Conv2d projects patches: each patch_size×patch_size region → embed_dim
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )
        
        # CLS token per frame
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_enc = SinusoidalPositionEncoding(embed_dim, self.num_patches + 1)
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        
        # Process all frames at once
        x = rearrange(x, 'b t c h w -> (b t) c h w')
        x = self.proj(x)  # [B*T, D, H/P, W/P]
        x = rearrange(x, 'b d h w -> b (h w) d')  # [B*T, N, D]
        
        # Add CLS token
        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=B*T)
        x = torch.cat([cls_tokens, x], dim=1)  # [B*T, N+1, D]
        
        x = self.pos_enc(x)
        x = self.norm(x)
        
        # Reshape back to [B, T, N+1, D]
        x = rearrange(x, '(b t) n d -> b t n d', b=B, t=T)
        return x


class AudioPatchEmbedding(nn.Module):
    """
    Convert mel spectrogram to patches.
    Input: [B, 1, n_mels, T] -> Output: [B, N+1, D]
    """
    
    def __init__(self, n_mels: int = 128, time_steps: int = 1000,
                 patch_size: Tuple[int, int] = (16, 16),
                 in_channels: int = 1, embed_dim: int = 256):
        super().__init__()
        self.n_mels = n_mels
        self.time_steps = time_steps
        
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )
        
        self.num_patches_h = n_mels // patch_size[0]
        self.num_patches_w = time_steps // patch_size[1]
        self.num_patches = self.num_patches_h * self.num_patches_w
        
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_enc = SinusoidalPositionEncoding(embed_dim, self.num_patches + 1)
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        
        # Handle variable time steps
        if x.shape[-1] < self.time_steps:
            x = F.pad(x, (0, self.time_steps - x.shape[-1]))
        elif x.shape[-1] > self.time_steps:
            x = x[:, :, :, :self.time_steps]
        
        x = self.proj(x)  # [B, D, H', W']
        x = rearrange(x, 'b d h w -> b (h w) d')  # [B, N, D]
        
        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=B)
        x = torch.cat([cls_tokens, x], dim=1)  # [B, N+1, D]
        
        x = self.pos_enc(x)
        x = self.norm(x)
        return x


# =============================================================================
# Transformer Encoder Layer (Pre-Norm)
# =============================================================================

class TransformerEncoderLayer(nn.Module):
    """Standard transformer encoder layer with pre-norm."""
    
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 512,
                 dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, src: torch.Tensor, 
                src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        src2 = self.norm1(src)
        src2, _ = self.self_attn(src2, src2, src2, attn_mask=src_mask)
        src = src + self.dropout1(src2)
        
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(F.gelu(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src


# =============================================================================
# Video Encoder (Lightweight ViViT — from scratch)
# =============================================================================

class VideoEncoder(nn.Module):
    """
    Lightweight Video Encoder — trained from scratch.
    
    Architecture:
    1. Patch embedding (Conv2d)
    2. Spatial Transformer ×3 (per-frame)
    3. Temporal Transformer ×2 (across frames)
    4. CLS token pooling
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        cfg = config["model"]["video_encoder"]
        self.embed_dim = cfg["embed_dim"]
        self.max_len = cfg["temporal_max_len"]
        
        # Patch embedding
        self.patch_embed = VideoPatchEmbedding(
            img_size=config["data"]["video"]["frame_size"],
            patch_size=cfg["patch_size"],
            embed_dim=self.embed_dim
        )
        
        num_patches = self.patch_embed.num_patches + 1
        
        # Spatial transformer layers
        self.spatial_layers = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=self.embed_dim,
                nhead=cfg["num_heads"],
                dim_feedforward=cfg["ff_dim"],
                dropout=cfg["dropout"]
            )
            for _ in range(cfg["spatial_layers"])
        ])
        
        # Temporal transformer layers
        self.temporal_cls = nn.Parameter(torch.randn(1, 1, self.embed_dim) * 0.02)
        self.temporal_pos_enc = SinusoidalPositionEncoding(self.embed_dim, self.max_len)
        
        self.temporal_layers = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=self.embed_dim,
                nhead=cfg["num_heads"],
                dim_feedforward=cfg["ff_dim"],
                dropout=cfg["dropout"]
            )
            for _ in range(cfg["temporal_layers"])
        ])
        
        self.norm = nn.LayerNorm(self.embed_dim)
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier uniform."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='linear')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor, 
                use_checkpoint: bool = False) -> torch.Tensor:
        B, T, C, H, W = x.shape
        
        # Spatial encoding
        x = self.patch_embed(x)  # [B, T, N+1, D]
        x = rearrange(x, 'b t n d -> (b t) n d')
        
        for layer in self.spatial_layers:
            x = layer(x)
        
        # Extract CLS tokens per frame
        frame_cls = x[:, 0, :]  # [B*T, D]
        frame_cls = rearrange(frame_cls, '(b t) d -> b t d', b=B, t=T)
        
        # Add temporal CLS token
        temporal_cls = repeat(self.temporal_cls, '1 1 d -> b 1 d', b=B)
        x = torch.cat([temporal_cls, frame_cls], dim=1)  # [B, T+1, D]
        x = self.temporal_pos_enc(x)
        
        for layer in self.temporal_layers:
            x = layer(x)
        
        x = self.norm(x[:, 0, :])  # [B, D]
        return x


# =============================================================================
# Audio Encoder (Lightweight AST — from scratch)
# =============================================================================

class AudioEncoder(nn.Module):
    """
    Lightweight Audio Spectrogram Transformer — trained from scratch.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        cfg = config["model"]["audio_encoder"]
        self.embed_dim = cfg["embed_dim"]
        
        # Calculate spectrogram dimensions
        n_mels = cfg["n_mels"]
        time_steps = int(config["data"]["audio"]["duration"] * 
                        cfg["sample_rate"] / cfg["hop_length"])
        
        # Patch embedding
        self.patch_embed = AudioPatchEmbedding(
            n_mels=n_mels,
            time_steps=time_steps,
            patch_size=tuple(cfg["patch_size"]),
            in_channels=1,
            embed_dim=self.embed_dim
        )
        
        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=self.embed_dim,
                nhead=cfg["num_heads"],
                dim_feedforward=cfg["ff_dim"],
                dropout=cfg["dropout"]
            )
            for _ in range(cfg["num_layers"])
        ])
        
        self.norm = nn.LayerNorm(self.embed_dim)
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier uniform."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='linear')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor, 
                use_checkpoint: bool = False) -> torch.Tensor:
        x = self.patch_embed(x)  # [B, N+1, D]
        
        for layer in self.layers:
            x = layer(x)
        
        x = self.norm(x[:, 0, :])  # [B, D]
        return x


# =============================================================================
# Fusion Module
# =============================================================================

class ConcatFusionMLP(nn.Module):
    """Late fusion: concatenate video + audio features, classify."""
    
    def __init__(self, video_dim: int, audio_dim: int,
                 hidden_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        
        self.fusion = nn.Sequential(
            nn.LayerNorm(video_dim + audio_dim),
            nn.Linear(video_dim + audio_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        # Initialize
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, video_feat: torch.Tensor, 
                audio_feat: torch.Tensor) -> torch.Tensor:
        x = torch.cat([video_feat, audio_feat], dim=-1)
        return self.fusion(x)


# =============================================================================
# Complete Model (From Scratch)
# =============================================================================

class MultimodalDeepfakeDetectorFromScratch(nn.Module):
    """
    Complete multimodal deepfake detection model — NO pretrained weights.
    
    All components initialized from scratch using Xavier/Kaiming initialization.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        
        # Encoders
        self.video_encoder = VideoEncoder(config)
        self.audio_encoder = AudioEncoder(config)
        
        # Fusion
        video_dim = config["model"]["video_encoder"]["embed_dim"]
        audio_dim = config["model"]["audio_encoder"]["embed_dim"]
        hidden_dim = config["model"]["fusion"]["hidden_dim"]
        num_classes = config["model"]["fusion"]["num_classes"]
        dropout = config["model"]["fusion"]["dropout"]
        
        self.fusion = ConcatFusionMLP(
            video_dim, audio_dim, hidden_dim, num_classes, dropout
        )
        
        self.use_checkpoint = config["training"].get("gradient_checkpointing", False)
    
    def forward(self, video: torch.Tensor, 
                audio: torch.Tensor) -> torch.Tensor:
        video_feat = self.video_encoder(video, use_checkpoint=self.use_checkpoint)
        audio_feat = self.audio_encoder(audio, use_checkpoint=self.use_checkpoint)
        logits = self.fusion(video_feat, audio_feat)
        return logits
    
    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}


# =============================================================================
# Factory
# =============================================================================

def create_model_from_scratch(config: Dict[str, Any]) -> MultimodalDeepfakeDetectorFromScratch:
    """Create model from scratch (no pretrained weights)."""
    model = MultimodalDeepfakeDetectorFromScratch(config)
    
    params = model.count_parameters()
    print(f"\nModel created (FROM SCRATCH):")
    print(f"  Total parameters: {params['total']:,}")
    print(f"  Trainable: {params['trainable']:,}")
    print(f"  Pretrained weights: NONE")
    
    return model
