"""Weak label generation from subtitles, metadata, and heuristics."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

import yaml

logger = logging.getLogger(__name__)


@dataclass
class WeakLabel:
    tag_id: str
    confidence: float
    source: str  # "subtitle_keyword", "metadata_prior", "maturity_mapping"
    evidence: str = ""


@dataclass
class SceneWeakLabels:
    scene_id: str
    labels: list[WeakLabel] = field(default_factory=list)


class WeakLabelGenerator:
    """Generate weak labels from subtitles and metadata using configurable heuristics."""

    def __init__(self, config: dict | None = None):
        self._config = config or {}
        self._keyword_rules = self._config.get("subtitle_keywords", {})
        self._genre_priors = self._config.get("metadata_priors", {}).get("genre_to_tone", {})
        self._maturity_map = self._config.get("metadata_priors", {}).get("maturity_to_violence", {})

    @classmethod
    def from_config_file(cls, path: str) -> WeakLabelGenerator:
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls(raw.get("weak_labels", raw))

    def generate_from_subtitle(
        self, scene_id: str, subtitle_text: str
    ) -> list[WeakLabel]:
        """Match subtitle text against keyword rules."""
        labels: list[WeakLabel] = []
        text_lower = subtitle_text.lower()

        for domain, severity_map in self._keyword_rules.items():
            if not isinstance(severity_map, dict):
                continue
            for severity, keywords in severity_map.items():
                if not isinstance(keywords, list):
                    continue
                for kw in keywords:
                    if re.search(rf"\b{re.escape(kw)}\b", text_lower):
                        confidence = _severity_to_confidence(severity)
                        labels.append(WeakLabel(
                            tag_id=f"{domain}.{severity}",
                            confidence=confidence,
                            source="subtitle_keyword",
                            evidence=f"keyword '{kw}' found in subtitle",
                        ))
                        break  # one match per severity level is enough

        return labels

    def generate_from_metadata(
        self, scene_id: str, metadata: dict[str, Any]
    ) -> list[WeakLabel]:
        """Generate weak labels from editorial metadata (genre, maturity)."""
        labels: list[WeakLabel] = []

        genres = metadata.get("genre", [])
        if isinstance(genres, str):
            genres = [genres]

        for genre in genres:
            genre_lower = genre.lower()
            if genre_lower in self._genre_priors:
                for tone_tag in self._genre_priors[genre_lower]:
                    labels.append(WeakLabel(
                        tag_id=f"emotional_tone.{tone_tag}",
                        confidence=0.5,
                        source="metadata_prior",
                        evidence=f"genre '{genre}' implies tone '{tone_tag}'",
                    ))

        rating = metadata.get("maturity_rating", "")
        if rating in self._maturity_map:
            violence = self._maturity_map[rating]
            labels.append(WeakLabel(
                tag_id=f"violence_level.severity.{violence}",
                confidence=0.6,
                source="maturity_mapping",
                evidence=f"maturity rating '{rating}' maps to violence '{violence}'",
            ))

        return labels

    def generate(
        self,
        scene_id: str,
        subtitle_text: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> SceneWeakLabels:
        labels = self.generate_from_subtitle(scene_id, subtitle_text)
        if metadata:
            labels.extend(self.generate_from_metadata(scene_id, metadata))
        return SceneWeakLabels(scene_id=scene_id, labels=labels)


def _severity_to_confidence(severity: str) -> float:
    return {"high": 0.9, "medium": 0.7, "low": 0.5}.get(severity, 0.5)
