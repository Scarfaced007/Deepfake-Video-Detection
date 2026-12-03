"""
Django Integration for Multimodal Deepfake Detection

This module provides the Django view functions for the web application.
It replaces the old CNN+LSTM model with the new Transformer-based model.
"""

import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from django.shortcuts import render, redirect
from django.conf import settings

# Add project root to path
PROJECT_DIR = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from data.dataset import FaceExtractor, AudioExtractor
from models.multimodal_model import MultimodalDeepfakeDetector
from inference.predict import DeepfakePredictor


# ── Model Configuration ──────────────────────────────────────────────────────

CONFIG_PATH = str(PROJECT_DIR / "configs" / "default.yaml")
MODEL_PATH = str(PROJECT_DIR / "checkpoints" / "best_model_stage2.pt")

# Initialize predictor (lazy loading)
_predictor = None

def get_predictor():
    """Get or create the predictor singleton."""
    global _predictor
    if _predictor is None:
        if not Path(MODEL_PATH).exists():
            raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
        _predictor = DeepfakePredictor(MODEL_PATH, CONFIG_PATH)
    return _predictor


# ── Django Views ─────────────────────────────────────────────────────────────

def index(request):
    """Handle video upload page."""
    from .forms import VideoUploadForm
    
    if request.method == 'GET':
        video_upload_form = VideoUploadForm()
        # Clear session
        for key in ['file_name', 'preprocessed_images', 'faces_cropped_images']:
            request.session.pop(key, None)
        return render(request, 'index.html', {"form": video_upload_form})
    
    else:
        video_upload_form = VideoUploadForm(request.POST, request.FILES)
        if video_upload_form.is_valid():
            video_file = video_upload_form.cleaned_data['upload_video_file']
            sequence_length = video_upload_form.cleaned_data['sequence_length']
            
            # Validate file
            if video_file.size > int(settings.MAX_UPLOAD_SIZE):
                video_upload_form.add_error("upload_video_file", "Maximum file size 100 MB")
                return render(request, 'index.html', {"form": video_upload_form})
            
            if sequence_length <= 0:
                video_upload_form.add_error("sequence_length", "Sequence Length must be greater than 0")
                return render(request, 'index.html', {"form": video_upload_form})
            
            # Save video
            video_file_ext = video_file.name.split('.')[-1]
            saved_video_file = f'uploaded_file_{int(time.time())}.{video_file_ext}'
            
            video_path = str(PROJECT_DIR / 'uploaded_videos' / saved_video_file)
            os.makedirs(os.path.dirname(video_path), exist_ok=True)
            
            with open(video_path, 'wb') as vFile:
                for chunk in video_file.chunks():
                    vFile.write(chunk)
            
            request.session['file_name'] = video_path
            request.session['sequence_length'] = sequence_length
            return redirect('ml_app:predict')
        
        return render(request, 'index.html', {"form": video_upload_form})


def predict_page(request):
    """Handle prediction and display results."""
    if request.method != "GET":
        return redirect('ml_app:home')
    
    if 'file_name' not in request.session:
        return redirect('ml_app:home')
    
    video_file = request.session['file_name']
    sequence_length = request.session.get('sequence_length', 16)
    video_file_name = Path(video_file).name
    
    try:
        # Get prediction
        predictor = get_predictor()
        result = predictor.predict_video(video_file)
        
        # Generate preprocessed images
        preprocessed_images = _save_preprocessed_frames(
            video_file, video_file_name, sequence_length
        )
        
        # Generate face cropped images
        faces_cropped_images = _save_face_cropped_frames(
            video_file, video_file_name, sequence_length
        )
        
        # Format output
        output = result['prediction']
        confidence = round(result['confidence'], 1)
        
        context = {
            'preprocessed_images': preprocessed_images,
            'faces_cropped_images': faces_cropped_images,
            'original_video': video_file_name,
            'output': output,
            'confidence': confidence,
            'video_confidence': round(result['video_confidence'], 1),
            'audio_confidence': round(result['audio_confidence'], 1),
            'fused_confidence': round(result['fused_confidence'], 1),
        }
        
        return render(request, 'predict.html', context)
    
    except Exception as e:
        print(f"Prediction error: {e}")
        return render(request, 'error.html', {'error': str(e)})


def _save_preprocessed_frames(video_path: str, video_name: str, 
                              num_frames: int) -> list:
    """Save preprocessed frames for display."""
    output_dir = PROJECT_DIR / 'uploaded_images'
    output_dir.mkdir(exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    
    saved = []
    for i, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame_name = f"{video_name}_preprocessed_{i+1}.png"
            frame_path = output_dir / frame_name
            cv2.imwrite(str(frame_path), frame)
            saved.append(frame_name)
    
    cap.release()
    return saved


def _save_face_cropped_frames(video_path: str, video_name: str,
                               num_frames: int) -> list:
    """Save face cropped frames for display."""
    output_dir = PROJECT_DIR / 'uploaded_images'
    output_dir.mkdir(exist_ok=True)
    
    face_extractor = FaceExtractor(
        method="mtcnn",
        device="cuda" if torch.cuda.is_available() else "cpu",
        output_size=224
    )
    
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    
    saved = []
    for i, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            face = face_extractor.extract_face(frame)
            if face is not None:
                frame_name = f"{video_name}_cropped_{i+1}.png"
                frame_path = output_dir / frame_name
                cv2.imwrite(str(frame_path), face)
                saved.append(frame_name)
    
    cap.release()
    return saved


def about(request):
    """About page."""
    return render(request, 'about.html')


def handler404(request, exception):
    """404 handler."""
    return render(request, '404.html', status=404)


# ── API Endpoint (for AJAX requests) ────────────────────────────────────────

from django.http import JsonResponse

def api_predict(request):
    """API endpoint for video prediction."""
    if request.method != 'POST':
        return JsonResponse({'error': 'Method not allowed'}, status=405)
    
    video_file = request.FILES.get('video')
    if not video_file:
        return JsonResponse({'error': 'No video file provided'}, status=400)
    
    # Save to temp file
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp:
        for chunk in video_file.chunks():
            tmp.write(chunk)
        tmp_path = tmp.name
    
    try:
        predictor = get_predictor()
        result = predictor.predict_video(tmp_path)
        
        return JsonResponse({
            'prediction': result['prediction'],
            'confidence': result['confidence'],
            'video_confidence': result['video_confidence'],
            'audio_confidence': result['audio_confidence'],
        })
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)
    finally:
        os.unlink(tmp_path)
