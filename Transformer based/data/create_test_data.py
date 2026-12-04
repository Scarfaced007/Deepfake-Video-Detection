"""
Generate synthetic test data for verifying the architecture.

Creates dummy videos with audio to test the full pipeline without requiring real deepfake datasets.
"""

import os
import numpy as np
import cv2
import subprocess
from pathlib import Path


def create_dummy_video(output_path: str, label: str = "FAKE", 
                       num_frames: int = 100, fps: int = 30,
                       with_audio: bool = True):
    """
    Create a dummy video for testing.
    
    FAKE videos: Random noise with synthetic face-like region
    REAL videos: Smooth gradient with consistent face-like region
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    height, width = 480, 640
    
    # Define the codec and create VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for i in range(num_frames):
        if label == "FAKE":
            # Random noise with inconsistent face region
            frame = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
            # Add face-like rectangle (random position)
            x = np.random.randint(100, 400)
            y = np.random.randint(100, 300)
            cv2.rectangle(frame, (x, y), (x+150, y+200), 
                         (np.random.randint(100, 255), 
                          np.random.randint(100, 255), 
                          np.random.randint(100, 255)), -1)
        else:
            # Smooth gradient with consistent face region
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            # Gradient background
            for y in range(height):
                frame[y, :, 0] = int(100 + 50 * np.sin(2 * np.pi * y / height + i * 0.1))
                frame[y, :, 1] = int(120 + 40 * np.cos(2 * np.pi * y / height + i * 0.1))
                frame[y, :, 2] = int(140 + 30 * np.sin(4 * np.pi * y / height + i * 0.1))
            
            # Consistent face region
            cv2.rectangle(frame, (250, 150), (400, 350), (200, 180, 160), -1)
            # Eyes
            cv2.circle(frame, (290, 220), 15, (255, 255, 255), -1)
            cv2.circle(frame, (360, 220), 15, (255, 255, 255), -1)
            cv2.circle(frame, (290, 220), 5, (0, 0, 0), -1)
            cv2.circle(frame, (360, 220), 5, (0, 0, 0), -1)
        
        out.write(frame)
    
    out.release()
    
    # Add audio if requested
    if with_audio:
        _add_audio(output_path, label)
    
    print(f"Created: {output_path}")


def _add_audio(video_path: str, label: str):
    """Add synthetic audio to video."""
    # Create WAV file with synthetic audio
    wav_path = video_path.replace('.mp4', '.wav')
    duration = 10  # seconds
    sample_rate = 16000
    
    if label == "FAKE":
        # Inconsistent audio (random frequency changes)
        t = np.linspace(0, duration, sample_rate * duration)
        audio = np.sin(2 * np.pi * 440 * t) * 0.3
        # Add random jumps
        for i in range(0, len(audio), sample_rate):
            freq = np.random.choice([220, 440, 880, 1760])
            end = min(i + sample_rate, len(audio))
            audio[i:end] = np.sin(2 * np.pi * freq * t[i:end]) * 0.3
    else:
        # Consistent audio
        t = np.linspace(0, duration, sample_rate * duration)
        audio = np.sin(2 * np.pi * 440 * t) * 0.3
    
    # Convert to 16-bit PCM
    audio = (audio * 32767).astype(np.int16)
    
    # Save as WAV using wave module
    import wave
    with wave.open(wav_path, 'w') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())
    
    # Combine with video using ffmpeg
    temp_path = video_path.replace('.mp4', '_temp.mp4')
    os.rename(video_path, temp_path)
    
    cmd = f'ffmpeg -y -i {temp_path} -i {wav_path} -c:v copy -c:a aac {video_path}'
    result = subprocess.run(cmd, shell=True, capture_output=True)
    
    os.unlink(temp_path)
    os.unlink(wav_path)
    
    if result.returncode != 0:
        # If ffmpeg fails, just keep the video without audio
        os.rename(temp_path, video_path)


def create_test_dataset(base_dir: str = "./data", num_videos_per_class: int = 10):
    """
    Create a small test dataset.
    
    Structure:
        data/
            train/
                FAKE/
                REAL/
            val/
                FAKE/
                REAL/
    """
    print("Creating test dataset...")
    
    splits = ['train', 'val']
    labels = ['FAKE', 'REAL']
    
    videos = []
    labels_list = []
    
    for split in splits:
        for label in labels:
            dir_path = os.path.join(base_dir, split, label)
            os.makedirs(dir_path, exist_ok=True)
            
            num_videos = num_videos_per_class if split == 'train' else max(2, num_videos_per_class // 3)
            
            for i in range(num_videos):
                video_path = os.path.join(dir_path, f"{label.lower()}_{i:04d}.mp4")
                create_dummy_video(video_path, label=label)
                videos.append(video_path)
                labels_list.append(0 if label == 'FAKE' else 1)
    
    print(f"\nCreated {len(videos)} test videos")
    print(f"  Train: {labels_list.count(0) + labels_list.count(1)} total")
    
    # Create CSV
    import pandas as pd
    df = pd.DataFrame({'video_path': videos, 'label': labels_list})
    df.to_csv(os.path.join(base_dir, 'dataset.csv'), index=False)
    print(f"  Saved to {os.path.join(base_dir, 'dataset.csv')}")
    
    return videos, labels_list


if __name__ == "__main__":
    create_test_dataset()
