"""
Multimodal Deepfake Detection - Model Architecture

Components:
1. Video Encoder: Vision Transformer with temporal attention
2. Audio Encoder: Audio Spectrogram Transformer (AST)  
3. Fusion Module: Concatenation + MLP classifier
4. Complete Multimodal Model

Memory-optimized for 8GB VRAM (laptop) and 40GB VRAM (HPC A100).
"""

import math
from typing import Optional, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


# =============================================================================
# Pretrained weight transfer (timm ViT Block -> our TransformerEncoderLayer)
# =============================================================================

def _copy_timm_block(timm_block_state: Dict[str, torch.Tensor],
                     layer: "TransformerEncoderLayer"):
    """Copy a timm ViT block into our pre-norm encoder layer (strict)."""
    mapped = {
        "norm1.weight": "norm1.weight",
        "norm1.bias": "norm1.bias",
        "attn.qkv.weight": "self_attn.in_proj_weight",
        "attn.qkv.bias": "self_attn.in_proj_bias",
        "attn.proj.weight": "self_attn.out_proj.weight",
        "attn.proj.bias": "self_attn.out_proj.bias",
        "norm2.weight": "norm2.weight",
        "norm2.bias": "norm2.bias",
        "mlp.fc1.weight": "linear1.weight",
        "mlp.fc1.bias": "linear1.bias",
        "mlp.fc2.weight": "linear2.weight",
        "mlp.fc2.bias": "linear2.bias",
    }
    ours = {k: timm_block_state[t] for t, k in mapped.items()}
    layer.load_state_dict(ours, strict=True)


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
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class LearnedPositionEncoding(nn.Module):
    """Learned positional encoding."""
    
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        self.pe = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


# =============================================================================
# Patch Embedding
# =============================================================================

class VideoPatchEmbedding(nn.Module):
    """
    Convert video frames to patch embeddings.
    Input: [B, T, C, H, W] -> Output: [B, T, N, D]
    where N = number of patches per frame, D = embed dim
    """
    
    def __init__(self, img_size: int = 224, patch_size: int = 16,
                 in_channels: int = 3, embed_dim: int = 384):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        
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
        
        # Add positional encoding
        x = self.pos_enc(x)
        x = self.norm(x)
        
        # Reshape back to [B, T, N+1, D]
        x = rearrange(x, '(b t) n d -> b t n d', b=B, t=T)
        
        return x


class AudioPatchEmbedding(nn.Module):
    """
    Convert mel spectrogram to patch embeddings for AST.
    Input: [B, 1, n_mels, T] -> Output: [B, N, D]
    """
    
    def __init__(self, img_size: Tuple[int, int] = (128, 1000),
                 patch_size: Tuple[int, int] = (16, 16),
                 in_channels: int = 1, embed_dim: int = 384):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )
        
        # Calculate number of patches
        self.num_patches_h = img_size[0] // patch_size[0]
        self.num_patches_w = img_size[1] // patch_size[1]
        self.num_patches = self.num_patches_h * self.num_patches_w
        
        # CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_enc = SinusoidalPositionEncoding(embed_dim, self.num_patches + 1)
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        
        # Handle variable time steps
        if x.shape[-1] < self.img_size[1]:
            x = F.pad(x, (0, self.img_size[1] - x.shape[-1]))
        elif x.shape[-1] > self.img_size[1]:
            x = x[:, :, :, :self.img_size[1]]
        
        x = self.proj(x)  # [B, D, H', W']
        x = rearrange(x, 'b d h w -> b (h w) d')  # [B, N, D]
        
        # Add CLS token
        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=B)
        x = torch.cat([cls_tokens, x], dim=1)  # [B, N+1, D]
        
        x = self.pos_enc(x)
        x = self.norm(x)
        
        return x


# =============================================================================
# Transformer Encoder Layer
# =============================================================================

class TransformerEncoderLayer(nn.Module):
    """Standard transformer encoder layer with pre-norm."""
    
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 1024,
                 dropout: float = 0.1, activation: str = "gelu"):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
        self.activation = F.gelu if activation == "gelu" else F.relu
    
    def forward(self, src: torch.Tensor, 
                src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Self-attention with pre-norm
        src2 = self.norm1(src)
        src2, _ = self.self_attn(src2, src2, src2, attn_mask=src_mask)
        src = src + self.dropout1(src2)
        
        # FFN with pre-norm
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        
        return src


# =============================================================================
# Video Encoder (ViViT-style)
# =============================================================================

class VideoEncoder(nn.Module):
    """
    Video encoder using Vision Transformer with temporal attention.
    
    Architecture:
    1. Spatial ViT processes each frame independently
    2. Temporal transformer aggregates frame-level CLS tokens
    
    Memory optimized with gradient checkpointing support.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        cfg = config["model"]["video_encoder"]
        
        self.temporal_dim = cfg["temporal_dim"]
        self.temporal_max_len = cfg["temporal_max_len"]
        
        # Patch embedding (shared across frames)
        self.patch_embed = VideoPatchEmbedding(
            img_size=config["data"]["video"]["frame_size"],
            patch_size=16,
            embed_dim=self.temporal_dim
        )
        
        num_spatial_patches = self.patch_embed.num_patches + 1  # +1 for CLS
        
        # Spatial transformer layers (pretrained donor blocks)
        self.spatial_layers = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=self.temporal_dim,
                nhead=cfg["temporal_heads"],
                dim_feedforward=self.temporal_dim * 4,
                dropout=cfg["dropout"]
            )
            for _ in range(cfg.get("spatial_layers", 4))
        ])
        
        # Temporal transformer layers
        # Input: sequence of frame CLS tokens
        self.temporal_pos_enc = SinusoidalPositionEncoding(
            self.temporal_dim, self.temporal_max_len
        )
        
        self.temporal_layers = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=self.temporal_dim,
                nhead=cfg["temporal_heads"],
                dim_feedforward=self.temporal_dim * 4,
                dropout=cfg["dropout"]
            )
            for _ in range(cfg["temporal_layers"])
        ])
        
        # Temporal CLS token
        self.temporal_cls = nn.Parameter(torch.randn(1, 1, self.temporal_dim) * 0.02)
        
        self.norm = nn.LayerNorm(self.temporal_dim)
        
        # Load pretrained weights if specified
        if cfg["pretrained"] != "none":
            self._load_pretrained(cfg["pretrained"])
        
        # Freeze backbone if specified
        if cfg["freeze_backbone"]:
            self._freeze_backbone()
    
    def _load_pretrained(self, pretrained: str):
        """Load pretrained ImageNet weights for spatial encoder."""
        try:
            import timm
            # Donor must match our embed dim: tiny=192, small=384, base=768
            donor = {192: "vit_tiny_patch16_224",
                     384: "vit_small_patch16_224",
                     768: "vit_base_patch16_224"}.get(self.temporal_dim,
                                                     "vit_small_patch16_224")
            pretrained_model = timm.create_model(donor, pretrained=True)

            # Copy patch embedding
            self.patch_embed.proj.weight.data = pretrained_model.patch_embed.proj.weight.data
            self.patch_embed.proj.bias.data = pretrained_model.patch_embed.proj.bias.data

            # Copy spatial transformer layers (if matching)
            for i, layer in enumerate(self.spatial_layers):
                if i < len(pretrained_model.blocks):
                    _copy_timm_block(pretrained_model.blocks[i].state_dict(), layer)

            print(f"Loaded {donor} pretrained weights for video encoder")
        except Exception as e:
            print(f"Warning: Could not load pretrained weights: {e}")
    
    def _freeze_backbone(self):
        """Freeze spatial layers for stage 1 training."""
        for param in self.patch_embed.parameters():
            param.requires_grad = False
        for layer in self.spatial_layers:
            for param in layer.parameters():
                param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze for stage 2 fine-tuning."""
        for param in self.parameters():
            param.requires_grad = True
    
    def forward(self, x: torch.Tensor, 
                use_checkpoint: bool = False) -> torch.Tensor:
        """
        Args:
            x: [B, T, C, H, W] video frames
        Returns:
            [B, temporal_dim] video embedding
        """
        B, T, C, H, W = x.shape
        
        # Spatial encoding
        x = self.patch_embed(x)  # [B, T, N+1, D]
        
        # Process each frame through spatial transformer
        x = rearrange(x, 'b t n d -> (b t) n d')
        
        for layer in self.spatial_layers:
            if use_checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(layer, x)
            else:
                x = layer(x)
        
        # Extract CLS tokens [B*T, D]
        frame_cls = x[:, 0, :]
        
        # Reshape to sequence [B, T, D]
        frame_cls = rearrange(frame_cls, '(b t) d -> b t d', b=B, t=T)
        
        # Add temporal CLS token
        temporal_cls = repeat(self.temporal_cls, '1 1 d -> b 1 d', b=B)
        x = torch.cat([temporal_cls, frame_cls], dim=1)  # [B, T+1, D]
        
        # Add temporal positional encoding
        x = self.temporal_pos_enc(x)
        
        # Temporal transformer
        for layer in self.temporal_layers:
            if use_checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(layer, x)
            else:
                x = layer(x)
        
        # Return temporal CLS token
        x = self.norm(x[:, 0, :])  # [B, D]
        
        return x


# =============================================================================
# Audio Encoder (AST-style)
# =============================================================================

class AudioEncoder(nn.Module):
    """
    Audio encoder using Audio Spectrogram Transformer (AST).
    
    Adapts Vision Transformer architecture for mel spectrogram input.
    Pretrained on AudioSet if available.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        cfg = config["model"]["audio_encoder"]
        
        self.audio_dim = cfg["audio_dim"]
        
        # Calculate spectrogram dimensions
        n_mels = cfg["n_mels"]
        time_steps = int(config["data"]["audio"]["duration"] * 
                        cfg["sample_rate"] / cfg["hop_length"])
        
        # Patch embedding
        self.patch_embed = AudioPatchEmbedding(
            img_size=(n_mels, time_steps),
            patch_size=(16, 16),
            in_channels=1,
            embed_dim=self.audio_dim
        )
        
        num_patches = self.patch_embed.num_patches + 1
        
        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=self.audio_dim,
                nhead=4,
                dim_feedforward=self.audio_dim * 4,
                dropout=cfg["dropout"]
            )
            for _ in range(4)
        ])
        
        self.norm = nn.LayerNorm(self.audio_dim)
        
        # Load pretrained if specified
        if cfg["pretrained"] != "none":
            self._load_pretrained(cfg["pretrained"])
        
        # Freeze if specified
        if cfg["freeze_backbone"]:
            self._freeze_backbone()
    
    def _load_pretrained(self, pretrained: str):
        """Load pretrained AudioSet weights."""
        try:
            import timm
            donor = {192: "vit_tiny_patch16_224",
                     384: "vit_small_patch16_224",
                     768: "vit_base_patch16_224"}.get(self.audio_dim,
                                                     "vit_small_patch16_224")
            pretrained_model = timm.create_model(donor, pretrained=True)

            # Copy weights (adapted for audio)
            self.patch_embed.proj.weight.data = pretrained_model.patch_embed.proj.weight.data.mean(
                dim=1, keepdim=True
            )
            self.patch_embed.proj.bias.data = pretrained_model.patch_embed.proj.bias.data

            for i, layer in enumerate(self.layers):
                if i < len(pretrained_model.blocks):
                    _copy_timm_block(pretrained_model.blocks[i].state_dict(), layer)

            print(f"Loaded {donor} weights (ImageNet-init, audio-adapted) for audio encoder")
        except Exception as e:
            print(f"Warning: Could not load pretrained weights: {e}")
    
    def _freeze_backbone(self):
        """Freeze for stage 1 training."""
        for param in self.patch_embed.parameters():
            param.requires_grad = False
        for layer in self.layers:
            for param in layer.parameters():
                param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze for stage 2 fine-tuning."""
        for param in self.parameters():
            param.requires_grad = True
    
    def forward(self, x: torch.Tensor,
                use_checkpoint: bool = False) -> torch.Tensor:
        """
        Args:
            x: [B, 1, n_mels, T] mel spectrogram
        Returns:
            [B, audio_dim] audio embedding
        """
        # Patch embedding
        x = self.patch_embed(x)  # [B, N+1, D]
        
        # Transformer layers
        for layer in self.layers:
            if use_checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(layer, x)
            else:
                x = layer(x)
        
        # Return CLS token
        x = self.norm(x[:, 0, :])  # [B, D]
        
        return x


# =============================================================================
# Fusion Module
# =============================================================================

class ConcatFusionMLP(nn.Module):
    """
    Late fusion via concatenation + MLP.
    Simple and effective for multimodal learning.
    """
    
    def __init__(self, video_dim: int, audio_dim: int, 
                 hidden_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        
        self.fusion = nn.Sequential(
            nn.LayerNorm(video_dim + audio_dim),
            nn.Linear(video_dim + audio_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
    
    def forward(self, video_feat: torch.Tensor, 
                audio_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            video_feat: [B, video_dim]
            audio_feat: [B, audio_dim]
        Returns:
            [B, num_classes] logits
        """
        x = torch.cat([video_feat, audio_feat], dim=-1)
        return self.fusion(x)


class AttentionFusion(nn.Module):
    """
    Attention-based fusion with cross-modal attention.
    More expressive but requires more memory.
    """
    
    def __init__(self, video_dim: int, audio_dim: int,
                 hidden_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        
        # Project to common dimension
        self.video_proj = nn.Linear(video_dim, hidden_dim)
        self.audio_proj = nn.Linear(audio_dim, hidden_dim)
        
        # Cross-attention
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, num_heads=4, dropout=dropout, batch_first=True
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, video_feat: torch.Tensor,
                audio_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            video_feat: [B, video_dim]
            audio_feat: [B, audio_dim]
        Returns:
            [B, num_classes] logits
        """
        # Project
        v = self.video_proj(video_feat).unsqueeze(1)  # [B, 1, H]
        a = self.audio_proj(audio_feat).unsqueeze(1)  # [B, 1, H]
        
        # Cross-attention: video attends to audio
        v2, _ = self.cross_attn(v, a, a)  # [B, 1, H]
        a2, _ = self.cross_attn(a, v, v)  # [B, 1, H]
        
        # Concatenate
        x = torch.cat([v2.squeeze(1), a2.squeeze(1)], dim=-1)  # [B, 2*H]
        
        return self.classifier(x)


# =============================================================================
# Complete Multimodal Model
# =============================================================================

class MultimodalDeepfakeDetector(nn.Module):
    """
    Complete multimodal deepfake detection model.
    
    Combines video and audio encoders with fusion module.
    Supports gradient checkpointing for memory efficiency.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        
        # Encoders
        self.video_encoder = VideoEncoder(config)
        self.audio_encoder = AudioEncoder(config)

        # Fusion
        video_dim = config["model"]["video_encoder"]["temporal_dim"]
        audio_dim = config["model"]["audio_encoder"]["audio_dim"]
        hidden_dim = config["model"]["fusion"]["hidden_dim"]
        num_classes = config["model"]["fusion"]["num_classes"]
        dropout = config["model"]["fusion"]["dropout"]

        fusion_type = config["model"]["fusion"]["type"]
        if fusion_type == "attention":
            self.fusion = AttentionFusion(
                video_dim, audio_dim, hidden_dim, num_classes, dropout
            )
        else:
            self.fusion = ConcatFusionMLP(
                video_dim, audio_dim, hidden_dim, num_classes, dropout
            )

        # Auxiliary heads: let each encoder learn standalone verdicts so one
        # modality cannot coast on the other's signal. Used as aux losses
        # during training; inference still uses the fused head.
        self.video_head = nn.Linear(video_dim, num_classes)
        self.audio_head = nn.Linear(audio_dim, num_classes)
        for m in (self.video_head, self.audio_head):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

        # Gradient checkpointing
        self.use_checkpoint = config["training"].get("gradient_checkpointing", False)

    def forward_with_aux(self, video: torch.Tensor,
                         audio: torch.Tensor):
        """Returns (fused_logits, video_logits, audio_logits)."""
        video_feat = self.video_encoder(video, use_checkpoint=self.use_checkpoint)
        audio_feat = self.audio_encoder(audio, use_checkpoint=self.use_checkpoint)
        logits = self.fusion(video_feat, audio_feat)
        return logits, self.video_head(video_feat), self.audio_head(audio_feat)
    
    def forward(self, video: torch.Tensor, 
                audio: torch.Tensor) -> torch.Tensor:
        """
        Args:
            video: [B, T, C, H, W] video frames
            audio: [B, 1, n_mels, T] mel spectrogram
        Returns:
            [B, num_classes] logits
        """
        # Encode video
        video_feat = self.video_encoder(video, use_checkpoint=self.use_checkpoint)
        
        # Encode audio
        audio_feat = self.audio_encoder(audio, use_checkpoint=self.use_checkpoint)
        
        # Fuse and classify
        logits = self.fusion(video_feat, audio_feat)
        
        return logits
    
    def get_video_embedding(self, video: torch.Tensor) -> torch.Tensor:
        """Get video-only embedding for analysis."""
        return self.video_encoder(video, use_checkpoint=self.use_checkpoint)
    
    def get_audio_embedding(self, audio: torch.Tensor) -> torch.Tensor:
        """Get audio-only embedding for analysis."""
        return self.audio_encoder(audio, use_checkpoint=self.use_checkpoint)
    
    def freeze_encoders(self):
        """Freeze both encoders for stage 1 training."""
        self.video_encoder._freeze_backbone()
        self.audio_encoder._freeze_backbone()
    
    def unfreeze_encoders(self):
        """Unfreeze encoders for stage 2 fine-tuning."""
        self.video_encoder.unfreeze_backbone()
        self.audio_encoder.unfreeze_backbone()
    
    def count_parameters(self) -> Dict[str, int]:
        """Count trainable and total parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable
        }


# =============================================================================
# Model Factory
# =============================================================================

def create_model(config: Dict[str, Any]) -> MultimodalDeepfakeDetector:
    """Create model from config."""
    model = MultimodalDeepfakeDetector(config)
    
    # Print model info
    params = model.count_parameters()
    print(f"\nModel created:")
    print(f"  Total parameters: {params['total']:,}")
    print(f"  Trainable: {params['trainable']:,}")
    print(f"  Frozen: {params['frozen']:,}")
    
    return model
