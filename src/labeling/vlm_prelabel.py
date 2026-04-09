"""VLM/LLM pre-labeling pipeline for annotator acceleration."""

from __future__ import annotations

import base64
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)


@dataclass
class VLMPrediction:
    tag_id: str
    category: str
    tag: str
    confidence: float


@dataclass
class ScenePreLabels:
    scene_id: str
    predictions: list[VLMPrediction] = field(default_factory=list)
    raw_response: str = ""
    model_used: str = ""


class VLMPreLabeler:
    """Generate candidate tags per scene using a Vision-Language Model."""

    def __init__(self, config: dict):
        self._model = config.get("model", "gpt-4o")
        self._fallback_model = config.get("fallback_model", "")
        self._max_frames = config.get("max_frames_per_scene", 4)
        self._temperature = config.get("temperature", 0.1)
        self._max_tokens = config.get("max_tokens", 1024)
        self._prompt_template = config.get("prompt_template", "")
        self._confidence_threshold = config.get("confidence_threshold", 0.6)
        self._human_review_threshold = config.get("human_review_threshold", 0.4)

    @classmethod
    def from_config_file(cls, path: str) -> VLMPreLabeler:
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls(raw.get("vlm_prelabeling", raw))

    def build_prompt(
        self,
        scene_context: dict[str, Any],
        taxonomy_categories: list[str],
    ) -> str:
        return self._prompt_template.format(
            genre=scene_context.get("genre", "unknown"),
            content_type=scene_context.get("content_type", "title"),
            title=scene_context.get("title", "Unknown"),
            scene_number=scene_context.get("scene_number", 0),
            total_scenes=scene_context.get("total_scenes", 0),
            duration_sec=scene_context.get("duration_sec", 0),
            subtitles=scene_context.get("subtitles", "(none)"),
            taxonomy_categories="\n".join(f"- {c}" for c in taxonomy_categories),
        )

    def prelabel_scene(
        self,
        scene_id: str,
        frames: list[np.ndarray],
        scene_context: dict[str, Any],
        taxonomy_categories: list[str],
    ) -> ScenePreLabels:
        """Generate pre-labels for a scene using the VLM API.

        This calls the OpenAI-compatible API. Override _call_vlm for other providers.
        """
        selected_frames = self._select_frames(frames)
        prompt = self.build_prompt(scene_context, taxonomy_categories)

        try:
            raw_response, model_used = self._call_vlm(prompt, selected_frames)
        except Exception as e:
            logger.error("VLM call failed for %s: %s", scene_id, e)
            return ScenePreLabels(scene_id=scene_id, raw_response=str(e))

        predictions = self._parse_response(raw_response)
        predictions = [
            p for p in predictions if p.confidence >= self._human_review_threshold
        ]

        return ScenePreLabels(
            scene_id=scene_id,
            predictions=predictions,
            raw_response=raw_response,
            model_used=model_used,
        )

    def _select_frames(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        if len(frames) <= self._max_frames:
            return frames
        indices = np.linspace(0, len(frames) - 1, self._max_frames, dtype=int)
        return [frames[i] for i in indices]

    def _call_vlm(
        self, prompt: str, frames: list[np.ndarray]
    ) -> tuple[str, str]:
        """Call an OpenAI-compatible VLM API. Returns (response_text, model_name)."""
        try:
            import httpx
        except ImportError:
            raise RuntimeError("httpx required for VLM API calls")

        import os
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY environment variable not set")

        image_content = []
        for frame in frames:
            b64 = self._encode_frame(frame)
            image_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"},
            })

        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}] + image_content,
            }
        ]

        model = self._model
        try:
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model,
                    "messages": messages,
                    "temperature": self._temperature,
                    "max_tokens": self._max_tokens,
                },
                timeout=60.0,
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            return text, model
        except Exception:
            if self._fallback_model:
                logger.warning("Primary VLM failed, trying fallback: %s", self._fallback_model)
                model = self._fallback_model
                raise  # In production, call fallback model here
            raise

    def _encode_frame(self, frame: np.ndarray) -> str:
        import cv2
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _parse_response(self, raw: str) -> list[VLMPrediction]:
        """Extract structured predictions from VLM JSON response."""
        try:
            json_match = raw
            if "```" in raw:
                parts = raw.split("```")
                for part in parts:
                    part = part.strip()
                    if part.startswith("json"):
                        part = part[4:].strip()
                    if part.startswith("{") or part.startswith("["):
                        json_match = part
                        break

            data = json.loads(json_match)
            tags = data.get("tags", data if isinstance(data, list) else [])
            predictions = []
            for tag_entry in tags:
                predictions.append(VLMPrediction(
                    tag_id=f"{tag_entry['category']}.{tag_entry['tag']}",
                    category=tag_entry["category"],
                    tag=tag_entry["tag"],
                    confidence=float(tag_entry.get("confidence", 0.5)),
                ))
            return predictions
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.warning("Failed to parse VLM response: %s", e)
            return []

    def needs_human_review(self, prelabels: ScenePreLabels) -> bool:
        if not prelabels.predictions:
            return True
        uncertain = [
            p for p in prelabels.predictions
            if self._human_review_threshold <= p.confidence < self._confidence_threshold
        ]
        return len(uncertain) > len(prelabels.predictions) * 0.3
