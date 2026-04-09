"""Shot boundary detection and scene segmentation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class Shot:
    """A single camera shot (between two cuts)."""

    index: int
    start_time_sec: float
    end_time_sec: float
    start_frame: int
    end_frame: int

    @property
    def duration_sec(self) -> float:
        return self.end_time_sec - self.start_time_sec

    @property
    def midpoint_sec(self) -> float:
        return (self.start_time_sec + self.end_time_sec) / 2.0


@dataclass
class Scene:
    """A scene composed of one or more sequential shots."""

    scene_id: str
    index: int
    start_time_sec: float
    end_time_sec: float
    shots: list[Shot] = field(default_factory=list)

    @property
    def duration_sec(self) -> float:
        return self.end_time_sec - self.start_time_sec

    @property
    def num_shots(self) -> int:
        return len(self.shots)

    @property
    def shot_midpoints_sec(self) -> list[float]:
        return [s.midpoint_sec for s in self.shots]


def detect_shots(
    video_path: str | Path,
    threshold: float = 27.0,
    min_scene_length_sec: float = 2.0,
) -> list[Shot]:
    """Detect shot boundaries using PySceneDetect's ContentDetector.

    Falls back to uniform segmentation if scenedetect is unavailable.
    """
    try:
        from scenedetect import open_video, SceneManager
        from scenedetect.detectors import ContentDetector
    except ImportError:
        logger.warning("scenedetect not installed; falling back to uniform segmentation")
        return _uniform_shots(video_path, segment_duration=10.0)

    video = open_video(str(video_path))
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(
        threshold=threshold,
        min_scene_len=int(min_scene_length_sec * video.frame_rate),
    ))
    scene_manager.detect_scenes(video)
    scene_list = scene_manager.get_scene_list()

    shots = []
    for i, (start, end) in enumerate(scene_list):
        shots.append(Shot(
            index=i,
            start_time_sec=start.get_seconds(),
            end_time_sec=end.get_seconds(),
            start_frame=start.get_frames(),
            end_frame=end.get_frames(),
        ))

    logger.info("Detected %d shots in %s", len(shots), video_path)
    return shots


def cluster_shots_into_scenes(
    shots: list[Shot],
    title_id: str,
    merge_threshold_sec: float = 3.0,
    min_scene_duration_sec: float = 2.0,
) -> list[Scene]:
    """Cluster sequential shots into scenes.

    Uses a simple temporal-gap heuristic: shots are merged into the same scene
    when the gap between them is zero (contiguous), and a new scene starts when
    a shot's visual content changes significantly (indicated by larger gaps in
    timestamps or simply by treating each detected shot boundary as a potential
    scene boundary, then merging short scenes).
    """
    if not shots:
        return []

    scenes: list[Scene] = []
    current_shots = [shots[0]]

    for shot in shots[1:]:
        current_duration = shot.end_time_sec - current_shots[0].start_time_sec
        if current_duration >= merge_threshold_sec:
            scenes.append(_make_scene(title_id, len(scenes), current_shots))
            current_shots = [shot]
        else:
            current_shots.append(shot)

    if current_shots:
        scenes.append(_make_scene(title_id, len(scenes), current_shots))

    scenes = _merge_short_scenes(scenes, title_id, min_scene_duration_sec)
    logger.info("Clustered %d shots into %d scenes for %s", len(shots), len(scenes), title_id)
    return scenes


def _make_scene(title_id: str, index: int, shots: list[Shot]) -> Scene:
    return Scene(
        scene_id=f"{title_id}_sc{index:04d}",
        index=index,
        start_time_sec=shots[0].start_time_sec,
        end_time_sec=shots[-1].end_time_sec,
        shots=list(shots),
    )


def _merge_short_scenes(
    scenes: list[Scene], title_id: str, min_duration: float
) -> list[Scene]:
    if not scenes:
        return scenes

    merged: list[Scene] = [scenes[0]]
    for scene in scenes[1:]:
        if merged[-1].duration_sec < min_duration:
            merged[-1].end_time_sec = scene.end_time_sec
            merged[-1].shots.extend(scene.shots)
        else:
            merged.append(scene)

    for i, scene in enumerate(merged):
        scene.index = i
        scene.scene_id = f"{title_id}_sc{i:04d}"

    return merged


def _uniform_shots(video_path: str | Path, segment_duration: float = 10.0) -> list[Shot]:
    """Fallback: create uniform-length pseudo-shots."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0.0
    finally:
        cap.release()

    shots = []
    t = 0.0
    idx = 0
    while t < duration:
        end = min(t + segment_duration, duration)
        shots.append(Shot(
            index=idx,
            start_time_sec=t,
            end_time_sec=end,
            start_frame=int(t * fps),
            end_frame=int(end * fps),
        ))
        t = end
        idx += 1
    return shots
