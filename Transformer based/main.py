"""
Main entry point for training the multimodal deepfake detection model.

Usage:
    python main.py --config configs/default.yaml
    python main.py --config configs/hpc.yaml  # For HPC training
"""

import os
import sys
import argparse
import yaml
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


def main():
    parser = argparse.ArgumentParser(description="Multimodal Deepfake Detection Training")
    parser.add_argument("--config", default="configs/default.yaml",
                        help="Path to config file")
    parser.add_argument("--resume", default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--stage", type=int, default=None, choices=[1, 2],
                        help="Training stage (1=fusion only, 2=full fine-tune)")
    args = parser.parse_args()
    
    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    print("="*60)
    print("Multimodal Deepfake Detection - Transformer Architecture")
    print("="*60)
    print(f"\nConfig: {args.config}")
    print(f"Hardware: {config.get('hardware', 'laptop')}")
    print(f"Video encoder: {config['model']['video_encoder']['type']}")
    print(f"Audio encoder: {config['model']['audio_encoder']['type']}")
    print(f"Fusion: {config['model']['fusion']['type']}")
    
    # Create output directories
    for path_key in ["checkpoints", "logs"]:
        os.makedirs(config["paths"][path_key], exist_ok=True)
    
    # Create model
    from models.multimodal_model import create_model
    model = create_model(config)
    
    # Create datasets
    from data.dataset import create_dataset_from_directory, get_dataloader
    
    data_root = Path(config["paths"]["data_root"])
    
    # Check if data directories exist
    train_dir = data_root / "train"
    val_dir = data_root / "val"
    
    if not train_dir.exists():
        print(f"\n⚠️  Training data not found at {train_dir}")
        print("Please organize your data as:")
        print("  data/")
        print("    train/")
        print("      FAKE/")
        print("        video1.mp4")
        print("        ...")
        print("      REAL/")
        print("        video2.mp4")
        print("        ...")
        print("    val/")
        print("      FAKE/")
        print("      REAL/")
        print("\nOr use create_dataset_from_csv() with a CSV file.")
        return
    
    print(f"\nLoading datasets...")
    train_dataset = create_dataset_from_directory(str(train_dir), config, train=True)
    val_dataset = create_dataset_from_directory(str(val_dir), config, train=False)
    
    train_loader = get_dataloader(train_dataset, config, train=True)
    val_loader = get_dataloader(val_dataset, config, train=False)
    
    # Create trainer
    from training.trainer import Trainer
    trainer = Trainer(model, config, train_loader, val_loader)
    
    # Resume from checkpoint if specified
    if args.resume:
        epoch, stage = trainer.load_checkpoint(args.resume)
        print(f"Resumed from epoch {epoch}, stage {stage}")
    
    # Run training
    if args.stage is None or args.stage == 1:
        trainer.train_stage1()
    
    if args.stage is None or args.stage == 2:
        trainer.train_stage2()
    
    # Save final history
    trainer.save_history()
    
    print("\n" + "="*60)
    print("Training Complete!")
    print(f"Best validation AUC: {trainer.best_val_auc:.2f}%")
    print("="*60)


if __name__ == "__main__":
    main()
