"""
Training script for from-scratch model (no pretrained weights).

Usage:
    python train_scratch.py --config configs/from_scratch.yaml
"""

import os
import sys
import argparse
import yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def main():
    parser = argparse.ArgumentParser(description="Train from scratch (no pretrained)")
    parser.add_argument("--config", default="configs/from_scratch.yaml")
    args = parser.parse_args()
    
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    print("="*60)
    print("Training FROM SCRATCH (No Pretrained Weights)")
    print("="*60)
    
    # Create model
    from models.from_scratch import create_model_from_scratch
    model = create_model_from_scratch(config)
    
    # Create datasets
    from data.dataset import create_dataset_from_directory, get_dataloader
    
    data_root = Path(config["paths"]["data_root"])
    train_dir = data_root / "train"
    val_dir = data_root / "val"
    
    if not train_dir.exists():
        print(f"\n⚠️  Training data not found at {train_dir}")
        print("Run: python data/create_test_data.py")
        return
    
    train_dataset = create_dataset_from_directory(str(train_dir), config, train=True)
    val_dataset = create_dataset_from_directory(str(val_dir), config, train=False)
    
    train_loader = get_dataloader(train_dataset, config, train=True)
    val_loader = get_dataloader(val_dataset, config, train=False)
    
    # Create trainer (modified for single-stage)
    from training.trainer import Trainer
    
    # Override to use only stage 1 config
    class ScratchTrainer(Trainer):
        def __init__(self, model, config, train_loader, val_loader):
            super().__init__(model, config, train_loader, val_loader)
            # Use stage 1 config for all settings
            self.train_config = config["training"]["stage1"]
        
        def train(self):
            """Single-stage training."""
            print("\n" + "="*60)
            print("Training From Scratch — Single Stage")
            print("="*60)
            
            optimizer = self._create_optimizer()
            scheduler = self._create_scheduler(optimizer)
            
            num_epochs = self.train_config["epochs"]
            
            for epoch in range(1, num_epochs + 1):
                train_loss, train_metrics = self._train_epoch(optimizer, epoch, num_epochs)
                scheduler.step()
                
                if self.val_loader:
                    val_loss, val_metrics = self._validate(epoch)
                    
                    if val_metrics['auc_roc'] > self.best_val_auc:
                        self.best_val_auc = val_metrics['auc_roc']
                        self._save_checkpoint(epoch, is_best=True)
                    
                    if self.early_stopping(val_metrics['auc_roc']):
                        print(f"\nEarly stopping at epoch {epoch}")
                        break
                
                self.history['train_loss'].append(train_loss)
                self.history['train_acc'].append(train_metrics['accuracy'])
                self.history['train_auc'].append(train_metrics['auc_roc'])
                
                if self.val_loader:
                    self.history['val_loss'].append(val_loss)
                    self.history['val_acc'].append(val_metrics['accuracy'])
                    self.history['val_auc'].append(val_metrics['auc_roc'])
                
                print(f"\nEpoch {epoch}/{num_epochs}: "
                      f"Train Loss={train_loss:.4f}, Acc={train_metrics['accuracy']:.2f}%")
                if self.val_loader:
                    print(f"  Val Loss={val_loss:.4f}, Acc={val_metrics['accuracy']:.2f}%, "
                          f"AUC={val_metrics['auc_roc']:.2f}%")
            
            return self.history
        
        def _create_optimizer(self):
            return torch.optim.AdamW(
                self.model.parameters(),
                lr=self.train_config["lr"],
                weight_decay=self.train_config["weight_decay"]
            )
        
        def _create_scheduler(self, optimizer):
            warmup = self.train_config["warmup_epochs"]
            total = self.train_config["epochs"]
            
            def lr_lambda(epoch):
                if epoch < warmup:
                    return epoch / warmup
                progress = (epoch - warmup) / (total - warmup)
                return 0.5 * (1 + np.cos(np.pi * progress))
            
            return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    trainer = ScratchTrainer(model, config, train_loader, val_loader)
    trainer.train()
    trainer.save_history()
    
    print(f"\nTraining complete! Best AUC: {trainer.best_val_auc:.2f}%")


if __name__ == "__main__":
    import numpy as np
    import torch
    main()
