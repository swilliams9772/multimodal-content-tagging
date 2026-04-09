"""Disagreement capture for subjective tags — preserve annotator diversity."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class AnnotatorLabel:
    annotator_id: str
    tag_id: str
    value: bool | float
    confidence: float = 1.0
    region: str = ""
    timestamp: str = ""


@dataclass
class SceneAnnotations:
    scene_id: str
    annotations: list[AnnotatorLabel] = field(default_factory=list)

    @property
    def annotator_ids(self) -> set[str]:
        return {a.annotator_id for a in self.annotations}

    @property
    def num_annotators(self) -> int:
        return len(self.annotator_ids)


class DisagreementTracker:
    """Track and analyze annotator disagreement for subjective tags."""

    def __init__(
        self,
        min_annotators: int = 3,
        disagreement_threshold: float = 0.4,
        subjective_tag_patterns: list[str] | None = None,
    ):
        self._min_annotators = min_annotators
        self._disagreement_threshold = disagreement_threshold
        self._subjective_patterns = subjective_tag_patterns or []
        self._store: dict[str, SceneAnnotations] = {}

    def add_annotation(
        self,
        scene_id: str,
        annotator_id: str,
        tag_id: str,
        value: bool | float,
        confidence: float = 1.0,
        region: str = "",
    ) -> None:
        if scene_id not in self._store:
            self._store[scene_id] = SceneAnnotations(scene_id=scene_id)

        self._store[scene_id].annotations.append(AnnotatorLabel(
            annotator_id=annotator_id,
            tag_id=tag_id,
            value=value,
            confidence=confidence,
            region=region,
        ))

    def get_tag_agreement(self, scene_id: str, tag_id: str) -> dict[str, Any]:
        """Compute agreement statistics for a specific tag on a scene."""
        scene_ann = self._store.get(scene_id)
        if not scene_ann:
            return {"agreement": None, "n_annotators": 0}

        relevant = [a for a in scene_ann.annotations if a.tag_id == tag_id]
        if len(relevant) < self._min_annotators:
            return {"agreement": None, "n_annotators": len(relevant), "insufficient": True}

        values = []
        for a in relevant:
            if isinstance(a.value, bool):
                values.append(1.0 if a.value else 0.0)
            else:
                values.append(float(a.value))

        values_arr = np.array(values)
        mean_val = float(values_arr.mean())
        std_val = float(values_arr.std())
        agreement = 1.0 - std_val  # simple agreement: low std = high agreement

        return {
            "agreement": agreement,
            "mean": mean_val,
            "std": std_val,
            "n_annotators": len(relevant),
            "values": values,
            "is_disagreement": agreement < (1.0 - self._disagreement_threshold),
        }

    def compute_krippendorff_alpha(
        self, scene_ids: list[str] | None = None, tag_id: str | None = None
    ) -> float:
        """Compute Krippendorff's alpha for inter-annotator reliability.

        Uses a simplified computation for binary/ordinal data.
        """
        if scene_ids is None:
            scene_ids = list(self._store.keys())

        all_annotators: set[str] = set()
        for sid in scene_ids:
            if sid in self._store:
                all_annotators |= self._store[sid].annotator_ids
        annotator_list = sorted(all_annotators)
        if len(annotator_list) < 2:
            return 1.0

        reliability_data: list[list[float | None]] = []
        for sid in scene_ids:
            scene_ann = self._store.get(sid)
            if not scene_ann:
                continue
            relevant = scene_ann.annotations
            if tag_id:
                relevant = [a for a in relevant if a.tag_id == tag_id]

            row: dict[str, list[float]] = {}
            for a in relevant:
                if a.annotator_id not in row:
                    row[a.annotator_id] = []
                v = 1.0 if a.value else 0.0 if isinstance(a.value, bool) else float(a.value)
                row[a.annotator_id].append(v)

            unit_row: list[float | None] = []
            for ann in annotator_list:
                if ann in row:
                    unit_row.append(float(np.mean(row[ann])))
                else:
                    unit_row.append(None)
            reliability_data.append(unit_row)

        if not reliability_data:
            return 1.0

        observed_disagreement = 0.0
        expected_disagreement = 0.0
        n_pairs = 0
        all_values: list[float] = []

        for row in reliability_data:
            present = [(i, v) for i, v in enumerate(row) if v is not None]
            for a_idx in range(len(present)):
                for b_idx in range(a_idx + 1, len(present)):
                    diff = (present[a_idx][1] - present[b_idx][1]) ** 2
                    observed_disagreement += diff
                    n_pairs += 1
            all_values.extend(v for _, v in present)

        if n_pairs == 0 or len(all_values) < 2:
            return 1.0

        observed_disagreement /= n_pairs

        n_vals = len(all_values)
        for i in range(n_vals):
            for j in range(i + 1, n_vals):
                expected_disagreement += (all_values[i] - all_values[j]) ** 2
        expected_disagreement /= n_vals * (n_vals - 1) / 2

        if expected_disagreement == 0:
            return 1.0

        return float(1.0 - observed_disagreement / expected_disagreement)

    def get_high_disagreement_scenes(
        self, tag_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Return scenes with high annotator disagreement."""
        results = []
        for scene_id in self._store:
            if tag_id:
                stats = self.get_tag_agreement(scene_id, tag_id)
                if stats.get("is_disagreement"):
                    results.append({"scene_id": scene_id, "tag_id": tag_id, **stats})
            else:
                tag_ids = {a.tag_id for a in self._store[scene_id].annotations}
                for tid in tag_ids:
                    stats = self.get_tag_agreement(scene_id, tid)
                    if stats.get("is_disagreement"):
                        results.append({"scene_id": scene_id, "tag_id": tid, **stats})
        return results

    def soft_label_distribution(
        self, scene_id: str, tag_id: str
    ) -> dict[str, float]:
        """Return a soft label distribution instead of hard consensus."""
        stats = self.get_tag_agreement(scene_id, tag_id)
        if stats.get("agreement") is None:
            return {"positive": 0.5, "negative": 0.5}
        mean = stats["mean"]
        return {"positive": mean, "negative": 1.0 - mean}
