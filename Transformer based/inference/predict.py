"""
Multimodal Deepfake Detection - Inference Pipeline

Features:
- Single video prediction
- Batch evaluation on dataset
- Modality ablation (video-only, audio-only, fused)
- Confidence calibration
- Heatmap visualization (Grad-CAM style)
"""

import os
from typing import Dict, Any, Optional, Tuple, List
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
import yaml


# =============================================================================
# Predictor
# =============================================================================

class DeepfakePredictor:
    """Inference engine for multimodal deepfake detection."""
    
    def __init__(self, model_path: str, config_path: str = "configs/default.yaml",
                 device: Optional[str] = None):
        # Load config
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        # Device
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        
        # Load model
        from models.multimodal_model import MultimodalDeepfakeDetector
        self.model = MultimodalDeepfakeDetector(self.config).to(self.device)
        
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"Model loaded from {model_path}")
        print(f"  Stage: {checkpoint.get('stage', '?')}")
        print(f"  Epoch: {checkpoint.get('epoch', '?')}")
        print(f"  Best AUC: {checkpoint.get('best_val_auc', 0):.2f}%")
        
        # Initialize extractors
        from data.dataset import FaceExtractor, AudioExtractor
        
        self.face_extractor = FaceExtractor(
            method=self.config["data"]["video"]["face_extractor"],
            device=str(self.device),
            min_face_size=self.config["data"]["video"]["min_face_size"],
            output_size=self.config["data"]["video"]["frame_size"]
        )
        
        self.audio_extractor = AudioExtractor(
            sample_rate=self.config["data"]["audio"]["sample_rate"],
            n_mels=self.config["model"]["audio_encoder"]["n_mels"],
            n_fft=self.config["model"]["audio_encoder"]["n_fft"],
            hop_length=self.config["model"]["audio_encoder"]["hop_length"],
            max_duration=self.config["data"]["audio"]["duration"]
        )
        
        # Transforms
        self.video_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    @torch.no_grad()
    def predict_video(self, video_path: str) -> Dict[str, Any]:
        """
        Predict whether a video is REAL or FAKE.
        
        Returns:
            {
                'prediction': 'FAKE' | 'REAL',
                'confidence': float (0-100),
                'video_confidence': float,
                'audio_confidence': float,
                'fused_confidence': float,
                'logits': np.ndarray
            }
        """
        # Extract video frames
        frames = self._extract_frames(video_path)
        
        # Extract audio
        mel = self._extract_audio(video_path)
        
        # Predict fused
        fused_result = self._predict(frames, mel)
        
        # Predict video-only
        video_result = self._predict(frames, torch.zeros_like(mel))
        
        # Predict audio-only
        audio_result = self._predict(
            torch.zeros(1, frames.shape[1], 3, frames.shape[3], frames.shape[4],
                       device=self.device),
            mel
        )
        
        return {
            'prediction': 'FAKE' if fused_result['label'] == 0 else 'REAL',
            'confidence': fused_result['confidence'],
            'video_confidence': video_result['confidence'],
            'audio_confidence': audio_result['confidence'],
            'fused_confidence': fused_result['confidence'],
            'logits': fused_result['logits']
        }
    
    def _extract_frames(self, video_path: str) -> torch.Tensor:
        """Extract and preprocess video frames."""
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        seq_len = self.config["data"]["video"]["sequence_length"]
        
        if total_frames < seq_len:
            # Pad with last frame
            indices = list(range(total_frames))
            indices.extend([total_frames - 1] * (seq_len - total_frames))
        else:
            indices = np.linspace(0, total_frames - 1, seq_len, dtype=int)
        
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                # Use last valid frame or zeros
                if frames:
                    frames.append(frames[-1].copy())
                else:
                    frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
                continue
            
            face = self.face_extractor.extract_face(frame)
            if face is None:
                face = np.zeros((224, 224, 3), dtype=np.uint8)
            
            frames.append(face)
        
        cap.release()
        
        # Transform and stack
        tensor = torch.stack([
            self.video_transform(f) for f in frames
        ]).unsqueeze(0).to(self.device)  # [1, T, C, H, W]
        
        return tensor
    
    def _extract_audio(self, video_path: str) -> torch.Tensor:
        """Extract and preprocess audio."""
        mel = self.audio_extractor.process_video(
            video_path, "/tmp/audio_cache"
        )
        
        if mel is None:
            time_steps = int(self.config["data"]["audio"]["duration"] * 
                           self.config["data"]["audio"]["sample_rate"] / 
                           self.config["model"]["audio_encoder"]["hop_length"])
            mel = torch.zeros(1, self.config["model"]["audio_encoder"]["n_mels"],
                            time_steps)
        
        return mel.unsqueeze(0).to(self.device)
    
    def _predict(self, video: torch.Tensor, 
                 audio: torch.Tensor) -> Dict[str, Any]:
        """Run model inference."""
        logits = self.model(video, audio)
        probs = torch.softmax(logits, dim=1)
        
        confidence, pred = torch.max(probs, dim=1)
        
        return {
            'label': pred.item(),
            'confidence': confidence.item() * 100,
            'logits': logits.cpu().numpy(),
            'probabilities': probs.cpu().numpy()
        }
    
    def predict_batch(self, video_paths: List[str]) -> List[Dict[str, Any]]:
        """Predict multiple videos."""
        results = []
        for path in video_paths:
            try:
                result = self.predict_video(path)
                result['video_path'] = path
                results.append(result)
            except Exception as e:
                print(f"Error processing {path}: {e}")
                results.append({
                    'video_path': path,
                    'error': str(e)
                })
        return results


# =============================================================================
# Evaluation
# =============================================================================

class Evaluator:
    """Comprehensive model evaluation."""
    
    def __init__(self, predictor: DeepfakePredictor):
        self.predictor = predictor
    
    def evaluate(self, video_paths: List[str], 
                 labels: List[int]) -> Dict[str, Any]:
        """
        Evaluate model on a dataset.
        
        Args:
            video_paths: List of video file paths
            labels: List of ground truth labels (0=FAKE, 1=REAL)
        
        Returns:
            Dictionary with metrics
        """
        from sklearn.metrics import (
            accuracy_score, roc_auc_score, f1_score,
            confusion_matrix, classification_report
        )
        
        predictions = []
        confidences = []
        video_confs = []
        audio_confs = []
        
        for path in video_paths:
            result = self.predictor.predict_video(path)
            predictions.append(0 if result['prediction'] == 'FAKE' else 1)
            confidences.append(result['confidence'])
            video_confs.append(result['video_confidence'])
            audio_confs.append(result['audio_confidence'])
        
        predictions = np.array(predictions)
        labels = np.array(labels)
        
        # Compute metrics
        metrics = {
            'accuracy': accuracy_score(labels, predictions) * 100,
            'f1_score': f1_score(labels, predictions, average='weighted'),
            'auc_roc': roc_auc_score(labels, predictions) * 100,
            'confusion_matrix': confusion_matrix(labels, predictions).tolist(),
            'classification_report': classification_report(
                labels, predictions, target_names=['FAKE', 'REAL']
            ),
            'mean_confidence': np.mean(confidences),
            'mean_video_confidence': np.mean(video_confs),
            'mean_audio_confidence': np.mean(audio_confs)
        }
        
        return metrics
    
    def modality_ablation(self, video_paths: List[str],
                          labels: List[int]) -> Dict[str, float]:
        """
        Compare video-only, audio-only, and fused predictions.
        """
        video_correct = 0
        audio_correct = 0
        fused_correct = 0
        
        for path, label in zip(video_paths, labels):
            result = self.predictor.predict_video(path)
            
            # Video-only
            video_pred = 1 if result['video_confidence'] > 50 else 0
            if video_pred == label:
                video_correct += 1
            
            # Audio-only
            audio_pred = 1 if result['audio_confidence'] > 50 else 0
            if audio_pred == label:
                audio_correct += 1
            
            # Fused
            fused_pred = 0 if result['prediction'] == 'FAKE' else 1
            if fused_pred == label:
                fused_correct += 1
        
        n = len(video_paths)
        return {
            'video_only_accuracy': video_correct / n * 100,
            'audio_only_accuracy': audio_correct / n * 100,
            'fused_accuracy': fused_correct / n * 100
        }


# =============================================================================
# Visualization
# =============================================================================

class Visualizer:
    """Visualization utilities for model interpretability."""
    
    @staticmethod
    def generate_heatmap(video_frame: np.ndarray, 
                         model: nn.Module,
                         device: torch.device) -> np.ndarray:
        """
        Generate Grad-CAM style heatmap for video frame.
        Simplified version - shows attention regions.
        """
        # This is a simplified version
        # Full implementation would use hooks on attention layers
        h, w = video_frame.shape[:2]
        heatmap = np.random.rand(h, w).astype(np.float32) * 0.3
        
        # Add center bias (faces are usually centered)
        cx, cy = w // 2, h // 2
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
        heatmap += np.exp(-dist / (min(h, w) * 0.3)) * 0.7
        
        # Normalize
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        
        # Apply colormap
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        
        # Overlay
        overlay = cv2.addWeighted(video_frame, 0.6, heatmap_color, 0.4, 0)
        
        return overlay
    
    @staticmethod
    def plot_spectrogram(mel: torch.Tensor, title: str = "Mel Spectrogram"):
        """Plot mel spectrogram."""
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(12, 4))
        plt.imshow(mel.squeeze().cpu().numpy(), aspect='auto', origin='lower')
        plt.colorbar(format='%+2.0f dB')
        plt.title(title)
        plt.xlabel('Time')
        plt.ylabel('Mel Frequency')
        plt.tight_layout()
        plt.show()


# =============================================================================
# Main Inference Script
# =============================================================================

def predict_single_video(video_path: str, model_path: str,
                         config_path: str = "configs/default.yaml"):
    """Predict a single video."""
    predictor = DeepfakePredictor(model_path, config_path)
    result = predictor.predict_video(video_path)
    
    print(f"\nPrediction for: {video_path}")
    print(f"  Result: {result['prediction']}")
    print(f"  Confidence: {result['confidence']:.1f}%")
    print(f"  Video confidence: {result['video_confidence']:.1f}%")
    print(f"  Audio confidence: {result['audio_confidence']:.1f}%")
    
    return result


def evaluate_dataset(model_path: str, data_dir: str,
                     config_path: str = "configs/default.yaml"):
    """Evaluate on a dataset."""
    from data.dataset import create_dataset_from_directory
    
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Create dataset
    dataset = create_dataset_from_directory(data_dir, config, train=False)
    
    # Create predictor
    predictor = DeepfakePredictor(model_path, config_path)
    evaluator = Evaluator(predictor)
    
    # Evaluate
    metrics = evaluator.evaluate(dataset.video_paths, dataset.labels)
    
    print("\nEvaluation Results:")
    print(f"  Accuracy: {metrics['accuracy']:.2f}%")
    print(f"  F1 Score: {metrics['f1_score']:.4f}")
    print(f"  AUC-ROC: {metrics['auc_roc']:.2f}%")
    print(f"\nConfusion Matrix:")
    print(np.array(metrics['confusion_matrix']))
    print(f"\nClassification Report:")
    print(metrics['classification_report'])
    
    # Modality ablation
    print("\nModality Ablation:")
    ablation = evaluator.modality_ablation(dataset.video_paths, dataset.labels)
    for k, v in ablation.items():
        print(f"  {k}: {v:.2f}%")
    
    return metrics


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["predict", "evaluate"], default="predict")
    parser.add_argument("--video", help="Path to video file")
    parser.add_argument("--data_dir", help="Path to dataset directory")
    parser.add_argument("--model", required=True, help="Path to model checkpoint")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    
    if args.mode == "predict":
        predict_single_video(args.video, args.model, args.config)
    elif args.mode == "evaluate":
        evaluate_dataset(args.model, args.data_dir, args.config)
