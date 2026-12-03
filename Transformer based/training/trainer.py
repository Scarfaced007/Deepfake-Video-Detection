"""
Multimodal Deepfake Detection - Training Pipeline

Features:
- Two-stage training (fusion-only → full fine-tuning)
- Mixed precision training (AMP)
- Gradient clipping
- Learning rate scheduling with warmup
- Comprehensive metrics logging
- Checkpoint management
"""

import os
import time
import json
from typing import Dict, Any, Optional, Tuple, List
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LambdaLR
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    confusion_matrix, precision_recall_curve
)
from tqdm import tqdm
import yaml


# =============================================================================
# Loss Functions
# =============================================================================

class FocalLoss(nn.Module):
    """Focal loss for class imbalance."""
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0,
                 label_smoothing: float = 0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
    
    def forward(self, inputs: torch.Tensor, 
                targets: torch.Tensor) -> torch.Tensor:
        ce_loss = nn.functional.cross_entropy(
            inputs, targets, label_smoothing=self.label_smoothing, reduction='none'
        )
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class WeightedCrossEntropyLoss(nn.Module):
    """Weighted cross-entropy loss."""
    
    def __init__(self, weights: torch.Tensor, label_smoothing: float = 0.0):
        super().__init__()
        self.weights = weights
        self.label_smoothing = label_smoothing
    
    def forward(self, inputs: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        return nn.functional.cross_entropy(
            inputs, targets, weight=self.weights.to(inputs.device),
            label_smoothing=self.label_smoothing
        )


# =============================================================================
# Metrics
# =============================================================================

class MetricsTracker:
    """Track and compute metrics during training."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.all_preds = []
        self.all_labels = []
        self.all_probs = []
    
    def update(self, preds: torch.Tensor, labels: torch.Tensor,
               probs: torch.Tensor):
        self.all_preds.extend(preds.cpu().numpy().tolist())
        self.all_labels.extend(labels.cpu().numpy().tolist())
        self.all_probs.extend(probs.cpu().numpy().tolist())
    
    def compute(self) -> Dict[str, float]:
        if not self.all_preds:
            return {}
        
        preds = np.array(self.all_preds)
        labels = np.array(self.all_labels)
        probs = np.array(self.all_probs)
        
        # Accuracy
        acc = accuracy_score(labels, preds) * 100
        
        # F1 score
        f1 = f1_score(labels, preds, average='weighted')
        
        # AUC-ROC (if binary)
        try:
            auc = roc_auc_score(labels, probs) * 100
        except:
            auc = 0.0
        
        # EER (Equal Error Rate)
        eer = self._compute_eer(labels, probs)
        
        return {
            'accuracy': acc,
            'f1_score': f1,
            'auc_roc': auc,
            'eer': eer
        }
    
    def _compute_eer(self, labels: np.ndarray, 
                     probs: np.ndarray) -> float:
        """Compute Equal Error Rate."""
        fpr, tpr, _ = precision_recall_curve(labels, probs)
        fnr = 1 - tpr
        
        # Find where FPR ≈ FNR
        eer_idx = np.argmin(np.abs(fpr - fnr))
        eer = (fpr[eer_idx] + fnr[eer_idx]) / 2
        return eer * 100


# =============================================================================
# Average Meter
# =============================================================================

class AverageMeter:
    """Computes and stores the average and current value."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


# =============================================================================
# Early Stopping
# =============================================================================

class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience: int = 5, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
        
        return self.early_stop


# =============================================================================
# Trainer
# =============================================================================

class Trainer:
    """Trainer for multimodal deepfake detection model."""
    
    def __init__(self, model: nn.Module, config: Dict[str, Any],
                 train_loader: DataLoader, val_loader: Optional[DataLoader] = None):
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        
        # Loss function
        self.criterion = self._create_loss()
        
        # Mixed precision
        self.use_amp = config["training"].get("mixed_precision", True)
        self.scaler = GradScaler(enabled=self.use_amp)
        
        # Output directories
        os.makedirs(config["paths"]["checkpoints"], exist_ok=True)
        os.makedirs(config["paths"]["logs"], exist_ok=True)
        
        # Training history
        self.history = {
            'train_loss': [], 'train_acc': [], 'train_auc': [],
            'val_loss': [], 'val_acc': [], 'val_auc': [],
            'lr': []
        }
        
        self.best_val_auc = 0.0
        self.early_stopping = EarlyStopping(patience=7)
    
    def _create_loss(self) -> nn.Module:
        """Create loss function based on config."""
        loss_config = self.config["training"]["loss"]
        
        if loss_config["type"] == "focal":
            return FocalLoss(
                alpha=0.25,
                gamma=loss_config["focal_gamma"],
                label_smoothing=self.config["training"]["stage1"]["label_smoothing"]
            )
        else:
            # Weighted cross-entropy
            weights = torch.tensor([1.0, loss_config["fake_weight"]])
            return WeightedCrossEntropyLoss(
                weights=weights,
                label_smoothing=self.config["training"]["stage1"]["label_smoothing"]
            )
    
    def _create_optimizer(self, stage: int) -> AdamW:
        """Create optimizer for given training stage."""
        if stage == 1:
            # Only fusion parameters
            params = self.model.fusion.parameters()
            lr = self.config["training"]["stage1"]["lr"]
        else:
            # All parameters with differential learning rates
            lr_encoder = self.config["training"]["stage2"]["lr_encoder"]
            lr_head = self.config["training"]["stage2"]["lr_head"]
            
            params = [
                {"params": self.model.video_encoder.parameters(), "lr": lr_encoder},
                {"params": self.model.audio_encoder.parameters(), "lr": lr_encoder},
                {"params": self.model.fusion.parameters(), "lr": lr_head}
            ]
            lr = lr_head
        
        return AdamW(
            params,
            lr=lr,
            weight_decay=self.config["training"][f"stage{stage}"]["weight_decay"]
        )
    
    def _create_scheduler(self, optimizer: AdamW, stage: int, 
                          steps_per_epoch: int) -> LambdaLR:
        """Create learning rate scheduler with warmup."""
        cfg = self.config["training"][f"stage{stage}"]
        warmup_epochs = cfg["warmup_epochs"]
        total_epochs = cfg["epochs"]
        
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return epoch / warmup_epochs
            else:
                # Cosine decay after warmup
                progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
                return 0.5 * (1 + np.cos(np.pi * progress))
        
        return LambdaLR(optimizer, lr_lambda)
    
    def train_stage1(self) -> Dict[str, Any]:
        """Stage 1: Train only the fusion head."""
        print("\n" + "="*60)
        print("STAGE 1: Training Fusion Head")
        print("="*60)
        
        # Freeze encoders
        self.model.freeze_encoders()
        
        # Optimizer and scheduler
        optimizer = self._create_optimizer(stage=1)
        scheduler = self._create_scheduler(optimizer, stage=1, 
                                           steps_per_epoch=len(self.train_loader))
        
        num_epochs = self.config["training"]["stage1"]["epochs"]
        
        for epoch in range(1, num_epochs + 1):
            # Train
            train_loss, train_metrics = self._train_epoch(optimizer, epoch, num_epochs)
            scheduler.step()
            
            # Validate
            if self.val_loader:
                val_loss, val_metrics = self._validate(epoch)
                
                # Log history
                self.history['val_loss'].append(val_loss)
                self.history['val_acc'].append(val_metrics['accuracy'])
                self.history['val_auc'].append(val_metrics['auc_roc'])
                
                # Save best model
                if val_metrics['auc_roc'] > self.best_val_auc:
                    self.best_val_auc = val_metrics['auc_roc']
                    self._save_checkpoint(epoch, stage=1, is_best=True)
            
            # Log training history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['train_auc'].append(train_metrics['auc_roc'])
            self.history['lr'].append(optimizer.param_groups[0]['lr'])
            
            # Print progress
            print(f"\nEpoch {epoch}/{num_epochs}: "
                  f"Train Loss={train_loss:.4f}, Acc={train_metrics['accuracy']:.2f}%, "
                  f"AUC={train_metrics['auc_roc']:.2f}%")
            if self.val_loader:
                print(f"  Val Loss={val_loss:.4f}, Acc={val_metrics['accuracy']:.2f}%, "
                      f"AUC={val_metrics['auc_roc']:.2f}%")
        
        return self.history
    
    def train_stage2(self) -> Dict[str, Any]:
        """Stage 2: Fine-tune entire model."""
        print("\n" + "="*60)
        print("STAGE 2: Full Model Fine-tuning")
        print("="*60)
        
        # Unfreeze encoders
        self.model.unfreeze_encoders()
        
        # Optimizer and scheduler
        optimizer = self._create_optimizer(stage=2)
        scheduler = self._create_scheduler(optimizer, stage=2,
                                           steps_per_epoch=len(self.train_loader))
        
        num_epochs = self.config["training"]["stage2"]["epochs"]
        
        for epoch in range(1, num_epochs + 1):
            # Train
            train_loss, train_metrics = self._train_epoch(optimizer, epoch, num_epochs)
            scheduler.step()
            
            # Validate
            if self.val_loader:
                val_loss, val_metrics = self._validate(epoch)
                
                # Log history
                self.history['val_loss'].append(val_loss)
                self.history['val_acc'].append(val_metrics['accuracy'])
                self.history['val_auc'].append(val_metrics['auc_roc'])
                
                # Save best model
                if val_metrics['auc_roc'] > self.best_val_auc:
                    self.best_val_auc = val_metrics['auc_roc']
                    self._save_checkpoint(epoch, stage=2, is_best=True)
                
                # Early stopping
                if self.early_stopping(val_metrics['auc_roc']):
                    print(f"\nEarly stopping at epoch {epoch}")
                    break
            
            # Log training history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['train_auc'].append(train_metrics['auc_roc'])
            self.history['lr'].append(optimizer.param_groups[0]['lr'])
            
            # Print progress
            print(f"\nEpoch {epoch}/{num_epochs}: "
                  f"Train Loss={train_loss:.4f}, Acc={train_metrics['accuracy']:.2f}%, "
                  f"AUC={train_metrics['auc_roc']:.2f}%")
            if self.val_loader:
                print(f"  Val Loss={val_loss:.4f}, Acc={val_metrics['accuracy']:.2f}%, "
                      f"AUC={val_metrics['auc_roc']:.2f}%")
        
        return self.history
    
    def _train_epoch(self, optimizer: AdamW, epoch: int, 
                     num_epochs: int) -> Tuple[float, Dict[str, float]]:
        """Train for one epoch."""
        self.model.train()
        
        losses = AverageMeter()
        metrics = MetricsTracker()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{num_epochs}")
        
        for batch_idx, (video, audio, labels) in enumerate(pbar):
            # Move to device
            video = video.to(self.device)
            audio = audio.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass with AMP
            with autocast(enabled=self.use_amp):
                logits = self.model(video, audio)
                loss = self.criterion(logits, labels)
            
            # Backward pass
            optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            
            # Gradient clipping
            if self.config["training"].get("gradient_clip", 0) > 0:
                self.scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config["training"]["gradient_clip"]
                )
            
            self.scaler.step(optimizer)
            self.scaler.update()
            
            # Compute metrics
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = logits.argmax(dim=1)
            
            losses.update(loss.item(), labels.size(0))
            metrics.update(preds, labels, probs)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{losses.avg:.4f}',
                'acc': f'{(preds == labels).float().mean().item()*100:.1f}%'
            })
        
        epoch_metrics = metrics.compute()
        return losses.avg, epoch_metrics
    
    @torch.no_grad()
    def _validate(self, epoch: int) -> Tuple[float, Dict[str, float]]:
        """Validate the model."""
        self.model.eval()
        
        losses = AverageMeter()
        metrics = MetricsTracker()
        
        for video, audio, labels in self.val_loader:
            video = video.to(self.device)
            audio = audio.to(self.device)
            labels = labels.to(self.device)
            
            with autocast(enabled=self.use_amp):
                logits = self.model(video, audio)
                loss = self.criterion(logits, labels)
            
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = logits.argmax(dim=1)
            
            losses.update(loss.item(), labels.size(0))
            metrics.update(preds, labels, probs)
        
        epoch_metrics = metrics.compute()
        return losses.avg, epoch_metrics
    
    def _save_checkpoint(self, epoch: int, stage: int, 
                         is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'stage': stage,
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'history': self.history,
            'best_val_auc': self.best_val_auc
        }
        
        # Save latest
        path = os.path.join(
            self.config["paths"]["checkpoints"],
            f"checkpoint_stage{stage}_latest.pt"
        )
        torch.save(checkpoint, path)
        
        # Save best
        if is_best:
            best_path = os.path.join(
                self.config["paths"]["checkpoints"],
                f"best_model_stage{stage}.pt"
            )
            torch.save(checkpoint, best_path)
            print(f"  → Saved best model (AUC: {self.best_val_auc:.2f}%)")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.history = checkpoint.get('history', self.history)
        self.best_val_auc = checkpoint.get('best_val_auc', 0.0)
        print(f"Loaded checkpoint from {path}")
        return checkpoint['epoch'], checkpoint['stage']
    
    def save_history(self):
        """Save training history to JSON."""
        path = os.path.join(self.config["paths"]["logs"], "training_history.json")
        with open(path, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"Training history saved to {path}")


# =============================================================================
# Training Script
# =============================================================================

def train(config_path: str = "configs/default.yaml"):
    """Main training function."""
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Create model
    from models.multimodal_model import create_model
    model = create_model(config)
    
    # Create datasets
    from data.dataset import create_dataset_from_directory, get_dataloader
    
    # TODO: Update with actual data paths
    train_dataset = create_dataset_from_directory(
        "data/train", config, train=True
    )
    val_dataset = create_dataset_from_directory(
        "data/val", config, train=False
    )
    
    train_loader = get_dataloader(train_dataset, config, train=True)
    val_loader = get_dataloader(val_dataset, config, train=False)
    
    # Create trainer
    trainer = Trainer(model, config, train_loader, val_loader)
    
    # Stage 1: Train fusion head
    trainer.train_stage1()
    
    # Stage 2: Fine-tune entire model
    trainer.train_stage2()
    
    # Save history
    trainer.save_history()
    
    print("\nTraining complete!")
    print(f"Best validation AUC: {trainer.best_val_auc:.2f}%")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    
    train(args.config)
