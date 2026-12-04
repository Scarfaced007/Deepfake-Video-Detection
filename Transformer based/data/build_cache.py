"""
One-time feature cache: frames (JPG) + mel spectrograms (.pt) per video.

Kaggle mp4s have sparse keyframes, so per-epoch cv2 seeking re-decodes
hundreds of frames per sampled frame (~1s/video/epoch). Caching once
(~1-2h for 3.5k videos) makes every training epoch minutes instead of
an hour, and the cache is reusable for HPC later.

Layout: <cache>/<split>/<LABEL>/<videostem>/ frame_00.jpg ... + mel.pt
Usage:
    .venv/Scripts/python data/build_cache.py --src ./data/full --dst ./data/cache --seq-len 12
"""

import argparse
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))


def process_one(args):
    src, dst_dir, seq_len, size, n_mels, sr, audio_len = args
    try:
        out_dir = dst_dir / src.stem
        if (out_dir / "mel.pt").exists() and len(list(out_dir.glob("frame_*.jpg"))) >= seq_len:
            return "skip"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Sequential decode (no seeking): fast even with sparse keyframes
        cap = cv2.VideoCapture(str(src))
        all_frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            all_frames.append(frame)
        cap.release()
        if not all_frames:
            return "no-frames"

        idxs = np.linspace(0, len(all_frames) - 1, seq_len, dtype=int)
        for i, idx in enumerate(idxs):
            f = cv2.resize(all_frames[int(idx)], (size, size))
            cv2.imwrite(str(out_dir / f"frame_{i:02d}.jpg"), f,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])

        # Audio -> mel, saved once
        import torchaudio
        fd, wav_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn",
                 "-acodec", "pcm_s16le", "-ar", str(sr), "-ac", "1", wav_path],
                capture_output=True, timeout=120)
            import wave
            with wave.open(wav_path, "r") as wf:
                raw = wf.readframes(wf.getnframes())
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if len(audio) < audio_len:
                audio = np.pad(audio, (0, audio_len - len(audio)))
            else:
                audio = audio[:audio_len]
            wav = torch.from_numpy(audio).unsqueeze(0)
            mel = torchaudio.transforms.MelSpectrogram(
                sample_rate=sr, n_mels=n_mels, n_fft=512,
                hop_length=512)(wav)
            mel = torchaudio.transforms.AmplitudeToDB()(mel)
            torch.save(mel, out_dir / "mel.pt")
        finally:
            if os.path.exists(wav_path):
                os.unlink(wav_path)
        return "ok"
    except Exception as e:
        return f"fail: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--seq-len", type=int, default=12)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    jobs = []
    for label in ["FAKE", "REAL"]:
        for split in ["train", "val"]:
            sdir = Path(args.src) / split / label
            if not sdir.exists():
                continue
            for src in sorted(sdir.glob("*.mp4")):
                dst = Path(args.dst) / split / label
                jobs.append((src, dst, args.seq_len, args.size, 128, 16000,
                             16000 * 10))

    print(f"{len(jobs)} videos to cache with {args.workers} workers")
    stats = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for r in tqdm(ex.map(process_one, jobs), total=len(jobs)):
            stats[r if r in ("ok", "skip", "no-frames") else "fail"] = \
                stats.get(r if r in ("ok", "skip", "no-frames") else "fail", 0) + 1
    print(stats)

    # Report failures verbosely (first few)
    print("done.")


if __name__ == "__main__":
    main()
