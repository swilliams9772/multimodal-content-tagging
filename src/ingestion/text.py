"""Text ingestion: subtitle parsing, OCR, and text alignment to scenes."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SubtitleEntry:
    index: int
    start_sec: float
    end_sec: float
    text: str


@dataclass
class OCRResult:
    """OCR output for a single frame."""

    frame_idx: int
    timestamp_sec: float
    texts: list[dict] = field(default_factory=list)  # [{text, confidence, bbox}]


@dataclass
class SceneText:
    """Aggregated text for a single scene."""

    scene_id: str
    subtitles: str
    ocr_text: str
    asr_text: str
    combined: str


def parse_srt(srt_path: str | Path) -> list[SubtitleEntry]:
    """Parse an SRT subtitle file."""
    try:
        import pysrt
        subs = pysrt.open(str(srt_path))
        entries = []
        for sub in subs:
            start = (sub.start.hours * 3600 + sub.start.minutes * 60
                     + sub.start.seconds + sub.start.milliseconds / 1000.0)
            end = (sub.end.hours * 3600 + sub.end.minutes * 60
                   + sub.end.seconds + sub.end.milliseconds / 1000.0)
            text = _clean_subtitle_text(sub.text)
            if text:
                entries.append(SubtitleEntry(index=sub.index, start_sec=start, end_sec=end, text=text))
        return entries
    except ImportError:
        return _parse_srt_fallback(srt_path)


def parse_vtt(vtt_path: str | Path) -> list[SubtitleEntry]:
    """Parse a WebVTT subtitle file."""
    try:
        import webvtt
        entries = []
        for i, caption in enumerate(webvtt.read(str(vtt_path))):
            text = _clean_subtitle_text(caption.text)
            if text:
                entries.append(SubtitleEntry(
                    index=i,
                    start_sec=_vtt_time_to_sec(caption.start),
                    end_sec=_vtt_time_to_sec(caption.end),
                    text=text,
                ))
        return entries
    except ImportError:
        logger.warning("webvtt-py not installed; cannot parse VTT files")
        return []


def run_ocr(
    frames: list[dict],
    languages: list[str] | None = None,
    confidence_threshold: float = 0.5,
) -> list[OCRResult]:
    """Run OCR on a list of frames.

    Args:
        frames: list of dicts with keys frame_idx, timestamp_sec, image (numpy H,W,C BGR)
    """
    try:
        import easyocr
    except ImportError:
        logger.warning("easyocr not installed; skipping OCR")
        return []

    if languages is None:
        languages = ["en"]

    reader = easyocr.Reader(languages, gpu=False)
    results = []
    for frame_info in frames:
        detections = reader.readtext(frame_info["image"])
        texts = []
        for bbox, text, conf in detections:
            if conf >= confidence_threshold and text.strip():
                texts.append({
                    "text": text.strip(),
                    "confidence": float(conf),
                    "bbox": bbox,
                })
        results.append(OCRResult(
            frame_idx=frame_info["frame_idx"],
            timestamp_sec=frame_info["timestamp_sec"],
            texts=texts,
        ))
    return results


def align_text_to_scenes(
    subtitles: list[SubtitleEntry],
    ocr_results: list[OCRResult],
    asr_segments: list[dict],
    scenes: list[dict],
) -> list[SceneText]:
    """Align subtitle, OCR, and ASR text to scene boundaries.

    Args:
        scenes: list of dicts with scene_id, start_time_sec, end_time_sec
        asr_segments: list of dicts with start, end, text
    """
    scene_texts = []
    for scene in scenes:
        s_start = scene["start_time_sec"]
        s_end = scene["end_time_sec"]

        sub_parts = [
            sub.text for sub in subtitles
            if _overlaps(sub.start_sec, sub.end_sec, s_start, s_end)
        ]

        ocr_parts = []
        for ocr in ocr_results:
            if s_start <= ocr.timestamp_sec <= s_end:
                ocr_parts.extend(t["text"] for t in ocr.texts)
        ocr_parts = list(dict.fromkeys(ocr_parts))  # deduplicate preserving order

        asr_parts = [
            seg["text"] for seg in asr_segments
            if _overlaps(seg["start"], seg["end"], s_start, s_end)
        ]

        sub_text = " ".join(sub_parts)
        ocr_text = " ".join(ocr_parts)
        asr_text = " ".join(asr_parts)

        combined_parts = [p for p in [sub_text, asr_text, ocr_text] if p]
        combined = " ".join(combined_parts)

        scene_texts.append(SceneText(
            scene_id=scene["scene_id"],
            subtitles=sub_text,
            ocr_text=ocr_text,
            asr_text=asr_text,
            combined=combined,
        ))

    return scene_texts


def _overlaps(start_a: float, end_a: float, start_b: float, end_b: float) -> bool:
    return start_a < end_b and end_a > start_b


def _clean_subtitle_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\{[^}]+\}", "", text)
    text = text.replace("\n", " ").strip()
    return text


def _vtt_time_to_sec(time_str: str) -> float:
    parts = time_str.split(":")
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s)
    elif len(parts) == 2:
        m, s = parts
        return int(m) * 60 + float(s)
    return float(time_str)


def _parse_srt_fallback(srt_path: str | Path) -> list[SubtitleEntry]:
    """Simple regex-based SRT parser as fallback."""
    content = Path(srt_path).read_text(encoding="utf-8", errors="replace")
    pattern = re.compile(
        r"(\d+)\s*\n"
        r"(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})\s*\n"
        r"((?:(?!\n\n).)*)",
        re.DOTALL,
    )
    entries = []
    for match in pattern.finditer(content):
        idx = int(match.group(1))
        start = _srt_time_to_sec(match.group(2))
        end = _srt_time_to_sec(match.group(3))
        text = _clean_subtitle_text(match.group(4))
        if text:
            entries.append(SubtitleEntry(index=idx, start_sec=start, end_sec=end, text=text))
    return entries


def _srt_time_to_sec(time_str: str) -> float:
    h, m, rest = time_str.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0
