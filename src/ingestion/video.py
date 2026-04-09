"""Video ingestion: frame sampling at multiple temporal resolutions."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision import transforms

logger = logging.getLogger(__name__)


class SamplingStrategy(str, Enum):
    UNIFORM = "uniform"
    KEYFRAME = "keyframe"
    SHOT_MIDPOINT = "shot_midpoint"


@dataclass
class SampledFrame:
    """A single sampled video frame with metadata."""

    frame_idx: int
    timestamp_sec: float
    image: np.ndarray  # H x W x C, BGR
    is_keyframe: bool = False


@dataclass
class VideoInfo:
    path: str
    fps: float
    total_frames: int
    duration_sec: float
    width: int
    height: int


def get_video_info(video_path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return VideoInfo(
            path=str(video_path),
            fps=fps,
            total_frames=total,
            duration_sec=total / fps if fps > 0 else 0.0,
            width=w,
            height=h,
        )
    finally:
        cap.release()


def sample_frames_uniform(
    video_path: str | Path,
    target_fps: float = 1.0,
    max_resolution: int = 720,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> list[SampledFrame]:
    """Sample frames at a uniform temporal rate."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    try:
        native_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / native_fps if native_fps > 0 else 0.0

        if end_sec is None:
            end_sec = duration
        end_sec = min(end_sec, duration)

        frame_interval = int(native_fps / target_fps) if target_fps > 0 else 1
        start_frame = int(start_sec * native_fps)
        end_frame = int(end_sec * native_fps)

        frames: list[SampledFrame] = []
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        for idx in range(start_frame, min(end_frame, total_frames), frame_interval):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                break

            frame = _resize_frame(frame, max_resolution)
            timestamp = idx / native_fps
            frames.append(SampledFrame(
                frame_idx=idx,
                timestamp_sec=timestamp,
                image=frame,
            ))

        logger.info("Sampled %d frames from %s (%.1fs–%.1fs at %.1f fps)",
                     len(frames), video_path, start_sec, end_sec, target_fps)
        return frames
    finally:
        cap.release()


def sample_frames_at_timestamps(
    video_path: str | Path,
    timestamps_sec: list[float],
    max_resolution: int = 720,
) -> list[SampledFrame]:
    """Sample frames at specific timestamps (e.g., shot midpoints)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    try:
        native_fps = cap.get(cv2.CAP_PROP_FPS)
        frames: list[SampledFrame] = []

        for ts in sorted(timestamps_sec):
            frame_idx = int(ts * native_fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue

            frame = _resize_frame(frame, max_resolution)
            frames.append(SampledFrame(
                frame_idx=frame_idx,
                timestamp_sec=ts,
                image=frame,
            ))

        return frames
    finally:
        cap.release()


def frames_to_tensor(
    frames: list[SampledFrame],
    resolution: int = 224,
    normalize: bool = True,
) -> torch.Tensor:
    """Convert sampled frames to a batched tensor suitable for model input.

    Returns: (N, C, H, W) float tensor.
    """
    transform_list = [
        transforms.ToPILImage(),
        transforms.Resize((resolution, resolution)),
        transforms.ToTensor(),
    ]
    if normalize:
        transform_list.append(
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        )

    transform = transforms.Compose(transform_list)

    tensors = []
    for sf in frames:
        rgb = cv2.cvtColor(sf.image, cv2.COLOR_BGR2RGB)
        tensors.append(transform(rgb))

    if not tensors:
        return torch.empty(0, 3, resolution, resolution)
    return torch.stack(tensors)


def _resize_frame(frame: np.ndarray, max_resolution: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if max(h, w) <= max_resolution:
        return frame
    scale = max_resolution / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
