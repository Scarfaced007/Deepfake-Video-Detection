"""
Multimodal Deepfake Detection - Data Pipeline
Handles face extraction, audio extraction, and dataset creation.
"""

import os
import glob
import subprocess
import warnings
from pathlib import Path
from typing import Tuple, Optional, List, Dict, Any

import cv2
import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

warnings.filterwarnings("ignore")


# =============================================================================
# Face Extraction
# =============================================================================

class FaceExtractor:
    """GPU-accelerated face extraction using MTCNN or RetinaFace."""
    
    def __init__(self, method: str = "mtcnn", device: str = "cuda", 
                 min_face_size: int = 40, output_size: int = 224):
        self.method = method
        self.device = device
        self.min_face_size = min_face_size
        self.output_size = output_size
        self._extractor = None
    
    def _init_mtcnn(self):
        if self._extractor is None:
            from facenet_pytorch import MTCNN
            self._extractor = MTCNN(
                keep_all=False,
                device=self.device,
                min_face_size=self.min_face_size,
                thresholds=[0.6, 0.7, 0.7],
                factor=0.709
            )
        return self._extractor
    
    def extract_face(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Extract face from a single frame. Returns cropped face or None."""
        if self.method == "mtcnn":
            return self._extract_mtcnn(frame)
        elif self.method == "retinaface":
            return self._extract_retinaface(frame)
        else:
            raise ValueError(f"Unknown face extractor: {self.method}")
    
    def _extract_mtcnn(self, frame: np.ndarray) -> Optional[np.ndarray]:
        mtcnn = self._init_mtcnn()
        # Convert BGR to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        
        # Detect and crop face
        face = mtcnn(pil_img)
        if face is None:
            return None
        
        # Convert tensor to numpy
        face_np = face.permute(1, 2, 0).cpu().numpy()
        face_np = (face_np * 255).clip(0, 255).astype(np.uint8)
        face_np = cv2.cvtColor(face_np, cv2.COLOR_RGB2BGR)
        return cv2.resize(face_np, (self.output_size, self.output_size))
    
    def _extract_retinaface(self, frame: np.ndarray) -> Optional[np.ndarray]:
        # Placeholder for RetinaFace implementation
        # Would use: from retinaface import RetinaFace
        raise NotImplementedError("RetinaFace not yet implemented")
    
    def extract_from_video(self, video_path: str, num_frames: int = 16,
                           random_start: bool = True) -> List[np.ndarray]:
        """Extract evenly-spaced face frames from a video."""
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames < num_frames:
            cap.release()
            return []
        
        # Calculate frame indices
        if random_start:
            start = np.random.randint(0, max(1, total_frames - num_frames * 3))
        else:
            start = 0
        
        indices = np.linspace(start, total_frames - 1, num_frames, dtype=int)
        
        faces = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue
            
            face = self.extract_face(frame)
            if face is not None:
                faces.append(face)
        
        cap.release()
        
        # Pad if needed
        while len(faces) < num_faces and faces:
            faces.append(faces[-1].copy())
        
        return faces[:num_frames]


# =============================================================================
# Audio Extraction
# =============================================================================

class AudioExtractor:
    """Extract audio from video and convert to mel spectrogram."""
    
    def __init__(self, sample_rate: int = 16000, n_mels: int = 128,
                 n_fft: int = 1024, hop_length: int = 512,
                 max_duration: float = 10.0):
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.max_duration = max_duration
        self.max_samples = int(sample_rate * max_duration)
    
    def extract_audio(self, video_path: str, output_wav: str) -> bool:
        """Extract audio track from video to WAV file."""
        cmd = [
            "ffmpeg", "-y", "-i", video_path,
            "-vn",  # No video
            "-acodec", "pcm_s16le",  # PCM 16-bit
            "-ar", str(self.sample_rate),  # Sample rate
            "-ac", "1",  # Mono
            output_wav
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, timeout=60)
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False
    
    def load_audio(self, wav_path: str) -> torch.Tensor:
        """Load audio file and return waveform tensor."""
        waveform, sr = torchaudio.load(wav_path)
        
        # Resample if needed
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)
        
        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        # Pad or truncate
        if waveform.shape[1] < self.max_samples:
            pad = self.max_samples - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, pad))
        else:
            waveform = waveform[:, :self.max_samples]
        
        return waveform
    
    def get_mel_spectrogram(self, waveform: torch.Tensor) -> torch.Tensor:
        """Convert waveform to mel spectrogram."""
        mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            power=2.0
        )
        mel = mel_transform(waveform)
        
        # Convert to dB
        mel = torchaudio.transforms.AmplitudeToDB()(mel)
        
        return mel  # [1, n_mels, time_steps]
    
    def process_video(self, video_path: str, output_dir: str) -> Optional[torch.Tensor]:
        """Extract audio from video and return mel spectrogram."""
        os.makedirs(output_dir, exist_ok=True)
        video_name = Path(video_path).stem
        wav_path = os.path.join(output_dir, f"{video_name}.wav")
        
        if not os.path.exists(wav_path):
            if not self.extract_audio(video_path, wav_path):
                return None
        
        try:
            waveform = self.load_audio(wav_path)
            mel = self.get_mel_spectrogram(waveform)
            return mel
        except Exception:
            return None


# =============================================================================
# Data Augmentation
# =============================================================================

class VideoAugmentation:
    """Video frame augmentation pipeline."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.enabled = config.get("enabled", True)
        
        self.train_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(config.get("horizontal_flip", 0.5)),
            transforms.RandomRotation(config.get("rotation", 10)),
            transforms.ColorJitter(
                brightness=config.get("color_jitter", 0.2),
                contrast=config.get("color_jitter", 0.2),
                saturation=config.get("color_jitter", 0.1)
            ),
            transforms.ToTensor(),
            transforms.RandomErasing(p=config.get("random_erasing", 0.2)),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        self.val_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def __call__(self, frames: torch.Tensor, train: bool = True) -> torch.Tensor:
        """Apply augmentation to a batch of frames."""
        transform = self.train_transform if train else self.val_transform
        augmented = []
        for frame in frames:
            augmented.append(transform(frame))
        return torch.stack(augmented)


class AudioAugmentation:
    """Audio spectrogram augmentation."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.freq_mask = config.get("audio_freq_mask", 15)
        self.time_mask = config.get("audio_time_mask", 35)
    
    def __call__(self, mel: torch.Tensor) -> torch.Tensor:
        """Apply SpecAugment to mel spectrogram."""
        if not self.config.get("enabled", True):
            return mel
        
        # Frequency masking
        if self.freq_mask > 0 and np.random.random() < 0.5:
            num_mels = mel.shape[-2]
            f = np.random.randint(0, min(self.freq_mask, num_mels))
            f0 = np.random.randint(0, max(1, num_mels - f))
            mel[:, f0:f0+f, :] = 0
        
        # Time masking
        if self.time_mask > 0 and np.random.random() < 0.5:
            num_steps = mel.shape[-1]
            t = np.random.randint(0, min(self.time_mask, num_steps))
            t0 = np.random.randint(0, max(1, num_steps - t))
            mel[:, :, t0:t0+t] = 0
        
        return mel


# =============================================================================
# Dataset
# =============================================================================

class MultimodalDeepfakeDataset(Dataset):
    """
    Dataset for multimodal deepfake detection.
    
    Expects:
        - Directory of videos (mp4, avi, etc.)
        - CSV with columns: video_path, label (FAKE/REAL)
    """
    
    def __init__(self, video_paths: List[str], labels: List[int],
                 config: Dict[str, Any], train: bool = True,
                 cache_dir: Optional[str] = None):
        self.video_paths = video_paths
        self.labels = labels
        self.config = config
        self.train = train
        self.cache_dir = cache_dir
        
        # Initialize extractors
        self.face_extractor = FaceExtractor(
            method=config["data"]["video"]["face_extractor"],
            device="cuda" if torch.cuda.is_available() else "cpu",
            min_face_size=config["data"]["video"]["min_face_size"],
            output_size=config["data"]["video"]["frame_size"]
        )
        
        self.audio_extractor = AudioExtractor(
            sample_rate=config["data"]["audio"]["sample_rate"],
            n_mels=config["model"]["audio_encoder"]["n_mels"],
            n_fft=config["model"]["audio_encoder"]["n_fft"],
            hop_length=config["model"]["audio_encoder"]["hop_length"],
            max_duration=config["data"]["audio"]["duration"]
        )
        
        # Augmentation
        self.video_aug = VideoAugmentation(config["data"]["augmentation"])
        self.audio_aug = AudioAugmentation(config["data"]["augmentation"])
        
        # Sequence length
        self.seq_len = config["data"]["video"]["sequence_length"]
        
        # Cache
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
    
    def __len__(self) -> int:
        return len(self.video_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        video_path = self.video_paths[idx]
        label = self.labels[idx]
        
        # Extract video frames
        frames = self._extract_frames(video_path)
        
        # Extract audio
        mel = self._extract_audio(video_path)
        
        # Apply augmentation
        if self.train:
            frames = self.video_aug(frames, train=True)
            mel = self.audio_aug(mel)
        else:
            frames = self.video_aug(frames, train=False)
        
        return frames, mel, label
    
    def _extract_frames(self, video_path: str) -> torch.Tensor:
        """Extract face frames from video."""
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames < self.seq_len:
            # Pad with last frame
            cap.release()
            return self._extract_with_padding(video_path)
        
        # Sample evenly spaced frames
        indices = np.linspace(0, total_frames - 1, self.seq_len, dtype=int)
        
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue
            
            face = self.face_extractor.extract_face(frame)
            if face is not None:
                frames.append(face)
        
        cap.release()
        
        # Pad if needed
        while len(frames) < self.seq_len and frames:
            frames.append(frames[-1].copy())
        
        if len(frames) < self.seq_len:
            # Return zeros if no faces found
            frames = [np.zeros((224, 224, 3), dtype=np.uint8)] * self.seq_len
        
        # Convert to tensor [T, C, H, W]
        tensor = torch.stack([
            torch.from_numpy(f).permute(2, 0, 1).float() / 255.0
            for f in frames[:self.seq_len]
        ])
        
        return tensor
    
    def _extract_with_padding(self, video_path: str) -> torch.Tensor:
        """Extract all available frames and pad to seq_len."""
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            face = self.face_extractor.extract_face(frame)
            if face is not None:
                frames.append(face)
        
        cap.release()
        
        if not frames:
            frames = [np.zeros((224, 224, 3), dtype=np.uint8)]
        
        # Repeat frames to fill seq_len
        while len(frames) < self.seq_len:
            frames.extend(frames[:min(len(frames), self.seq_len - len(frames))])
        
        tensor = torch.stack([
            torch.from_numpy(f).permute(2, 0, 1).float() / 255.0
            for f in frames[:self.seq_len]
        ])
        
        return tensor
    
    def _extract_audio(self, video_path: str) -> torch.Tensor:
        """Extract mel spectrogram from video audio."""
        mel = self.audio_extractor.process_video(
            video_path,
            self.cache_dir or "/tmp/audio_cache"
        )
        
        if mel is None:
            # Return zeros if audio extraction fails
            time_steps = int(self.config["data"]["audio"]["duration"] * 
                           self.config["data"]["audio"]["sample_rate"] / 
                           self.config["model"]["audio_encoder"]["hop_length"])
            mel = torch.zeros(1, self.config["model"]["audio_encoder"]["n_mels"], 
                            time_steps)
        
        return mel


# =============================================================================
# Utility Functions
# =============================================================================

def create_dataset_from_directory(data_dir: str, config: Dict[str, Any],
                                  train: bool = True) -> MultimodalDeepfakeDataset:
    """Create dataset from directory structure."""
    video_paths = []
    labels = []
    
    # Supported extensions
    extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.webm']
    
    # Search for videos
    for ext in extensions:
        video_paths.extend(glob.glob(os.path.join(data_dir, '**', ext), recursive=True))
    
    # Infer labels from directory names (FAKE/REAL)
    for path in video_paths:
        label_str = Path(path).parent.name.upper()
        if 'FAKE' in label_str or 'DEEPFAKE' in label_str:
            labels.append(0)
        elif 'REAL' in label_str or 'ORIGINAL' in label_str:
            labels.append(1)
        else:
            # Default to FAKE if unclear
            labels.append(0)
    
    print(f"Found {len(video_paths)} videos")
    print(f"  FAKE: {labels.count(0)}, REAL: {labels.count(1)}")
    
    return MultimodalDeepfakeDataset(video_paths, labels, config, train=train)


def create_dataset_from_csv(csv_path: str, config: Dict[str, Any],
                            train: bool = True) -> MultimodalDeepfakeDataset:
    """Create dataset from CSV file with video_path,label columns."""
    import pandas as pd
    
    df = pd.read_csv(csv_path)
    video_paths = df['video_path'].tolist()
    labels = [0 if l.upper() == 'FAKE' else 1 for l in df['label'].tolist()]
    
    return MultimodalDeepfakeDataset(video_paths, labels, config, train=train)


def get_dataloader(dataset: MultimodalDeepfakeDataset, config: Dict[str, Any],
                   train: bool = True) -> DataLoader:
    """Create DataLoader from dataset."""
    batch_size = config["training"]["stage1" if train else "stage2"]["batch_size"]
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=4 if train else 2,
        pin_memory=True,
        drop_last=train
    )
