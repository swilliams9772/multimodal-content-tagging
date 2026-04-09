"""Audio ingestion: track extraction, feature computation, and ASR."""

from __future__ import annotations

import logging
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000


@dataclass
class AudioSegment:
    """An audio segment aligned to a scene."""

    scene_id: str
    start_sec: float
    end_sec: float
    waveform: np.ndarray  # (samples,) float32
    sample_rate: int = SAMPLE_RATE


@dataclass
class ASRResult:
    """Automatic speech recognition output."""

    scene_id: str
    text: str
    language: str
    segments: list[dict]  # [{start, end, text}, ...]
    confidence: float


def extract_audio_track(
    video_path: str | Path,
    output_path: str | Path | None = None,
    track_index: int = 0,
    sample_rate: int = SAMPLE_RATE,
) -> Path:
    """Extract an audio track from video using ffmpeg."""
    if output_path is None:
        output_path = Path(tempfile.mktemp(suffix=".wav"))

    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-map", f"0:a:{track_index}",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-f", "wav",
        str(output_path),
    ]
    try:
        subprocess.run(cmd, capture_output=True, check=True)
    except subprocess.CalledProcessError as e:
        logger.error("ffmpeg audio extraction failed: %s", e.stderr.decode())
        raise
    except FileNotFoundError:
        raise RuntimeError("ffmpeg not found; install ffmpeg to extract audio tracks")

    return Path(output_path)


def load_audio(
    audio_path: str | Path,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Load an audio file as a mono float32 waveform."""
    try:
        import librosa
        waveform, _ = librosa.load(str(audio_path), sr=sample_rate, mono=True)
        return waveform
    except ImportError:
        import torchaudio
        waveform, sr = torchaudio.load(str(audio_path))
        if sr != sample_rate:
            resampler = torchaudio.transforms.Resample(sr, sample_rate)
            waveform = resampler(waveform)
        return waveform.mean(dim=0).numpy()


def segment_audio_by_scenes(
    waveform: np.ndarray,
    scenes: list[dict],
    sample_rate: int = SAMPLE_RATE,
) -> list[AudioSegment]:
    """Split a full waveform into scene-aligned segments.

    Args:
        scenes: list of dicts with keys scene_id, start_time_sec, end_time_sec
    """
    segments = []
    for scene in scenes:
        start_sample = int(scene["start_time_sec"] * sample_rate)
        end_sample = int(scene["end_time_sec"] * sample_rate)
        end_sample = min(end_sample, len(waveform))
        if start_sample >= end_sample:
            continue
        segments.append(AudioSegment(
            scene_id=scene["scene_id"],
            start_sec=scene["start_time_sec"],
            end_sec=scene["end_time_sec"],
            waveform=waveform[start_sample:end_sample],
            sample_rate=sample_rate,
        ))
    return segments


def compute_mel_spectrogram(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_mels: int = 128,
    n_fft: int = 1024,
    hop_length: int = 512,
) -> torch.Tensor:
    """Compute log-mel spectrogram from waveform."""
    try:
        import librosa
        mel = librosa.feature.melspectrogram(
            y=waveform, sr=sample_rate, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length,
        )
        log_mel = librosa.power_to_db(mel, ref=np.max)
        return torch.from_numpy(log_mel).float()
    except ImportError:
        wav_tensor = torch.from_numpy(waveform).unsqueeze(0)
        mel_transform = torch.nn.Sequential(
            torchaudio.transforms.MelSpectrogram(
                sample_rate=sample_rate, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length,
            ),
            torchaudio.transforms.AmplitudeToDB(),
        )
        return mel_transform(wav_tensor).squeeze(0)


def compute_mfcc(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_mfcc: int = 40,
) -> torch.Tensor:
    """Compute MFCCs from waveform."""
    import librosa
    mfcc = librosa.feature.mfcc(y=waveform, sr=sample_rate, n_mfcc=n_mfcc)
    return torch.from_numpy(mfcc).float()


def run_asr(
    audio_path: str | Path,
    model_name: str = "base",
    language: str | None = None,
) -> ASRResult:
    """Run Whisper ASR on an audio file."""
    try:
        import whisper
    except ImportError:
        raise RuntimeError("openai-whisper not installed; pip install openai-whisper")

    model = whisper.load_model(model_name)
    result = model.transcribe(
        str(audio_path),
        language=language,
        verbose=False,
    )

    segments = [
        {"start": seg["start"], "end": seg["end"], "text": seg["text"].strip()}
        for seg in result.get("segments", [])
    ]

    avg_confidence = np.mean([
        seg.get("avg_logprob", -1.0) for seg in result.get("segments", [])
    ]) if result.get("segments") else 0.0

    return ASRResult(
        scene_id="",
        text=result.get("text", "").strip(),
        language=result.get("language", language or "unknown"),
        segments=segments,
        confidence=float(np.exp(avg_confidence)),
    )
