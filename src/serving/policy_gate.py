"""Policy-sensitive review threshold routing."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PolicyDecision:
    tag_id: str
    probability: float
    action: str  # "auto_approve", "human_review", "block"
    reason: str = ""


@dataclass
class ScenePolicyResult:
    scene_id: str
    decisions: list[PolicyDecision] = field(default_factory=list)
    requires_human_review: bool = False
    blocked_tags: list[str] = field(default_factory=list)

    @property
    def auto_approved(self) -> bool:
        return not self.requires_human_review and not self.blocked_tags


class PolicyGate:
    """Apply confidence thresholds for policy-sensitive tags.

    Routes low-confidence or high-severity predictions to human review.
    """

    def __init__(
        self,
        sensitive_tags: list[str] | None = None,
        human_review_threshold: float = 0.7,
        auto_approve_threshold: float = 0.95,
        block_threshold: float = 0.3,
    ):
        self._sensitive = set(sensitive_tags or [])
        self._review_thresh = human_review_threshold
        self._approve_thresh = auto_approve_threshold
        self._block_thresh = block_threshold

    def evaluate_scene(
        self,
        scene_id: str,
        tag_predictions: dict[str, float],
        uncertainty_scores: dict[str, float] | None = None,
        content_target_audience: str = "",
    ) -> ScenePolicyResult:
        """Evaluate policy gates for a scene's predictions.

        Args:
            tag_predictions: {tag_id: probability}
            uncertainty_scores: {tag_id: uncertainty} (optional)
            content_target_audience: e.g., "children", "general", "mature"
        """
        decisions = []
        requires_review = False
        blocked = []

        for tag_id, prob in tag_predictions.items():
            is_sensitive = self._is_sensitive(tag_id)
            uncertainty = (uncertainty_scores or {}).get(tag_id, 0.0)

            action, reason = self._decide(
                tag_id, prob, uncertainty, is_sensitive, content_target_audience
            )

            decisions.append(PolicyDecision(
                tag_id=tag_id,
                probability=prob,
                action=action,
                reason=reason,
            ))

            if action == "human_review":
                requires_review = True
            elif action == "block":
                blocked.append(tag_id)

        return ScenePolicyResult(
            scene_id=scene_id,
            decisions=decisions,
            requires_human_review=requires_review,
            blocked_tags=blocked,
        )

    def _is_sensitive(self, tag_id: str) -> bool:
        if tag_id in self._sensitive:
            return True
        for pattern in self._sensitive:
            if tag_id.startswith(pattern):
                return True
        return False

    def _decide(
        self,
        tag_id: str,
        prob: float,
        uncertainty: float,
        is_sensitive: bool,
        audience: str,
    ) -> tuple[str, str]:
        is_children = audience.lower() in ("children", "kids", "family")

        if is_sensitive and is_children and prob > self._block_thresh:
            return "human_review", f"Sensitive tag '{tag_id}' on children's content"

        if is_sensitive:
            if prob >= self._approve_thresh and uncertainty < 0.1:
                return "auto_approve", "High confidence on sensitive tag"
            elif prob >= self._review_thresh:
                return "human_review", (
                    f"Sensitive tag above review threshold "
                    f"(prob={prob:.2f}, uncertainty={uncertainty:.2f})"
                )
            elif prob >= self._block_thresh:
                return "human_review", "Moderate confidence on sensitive tag"
            else:
                return "auto_approve", "Low probability for sensitive tag"

        if prob >= self._approve_thresh:
            return "auto_approve", "High confidence"
        elif uncertainty > 0.3:
            return "human_review", f"High uncertainty ({uncertainty:.2f})"
        else:
            return "auto_approve", "Sufficient confidence"

    def get_review_queue(
        self,
        scene_results: list[ScenePolicyResult],
    ) -> list[dict[str, Any]]:
        """Get ordered list of scenes needing human review."""
        queue = []
        for result in scene_results:
            if not result.requires_human_review and not result.blocked_tags:
                continue
            review_tags = [
                d for d in result.decisions
                if d.action in ("human_review", "block")
            ]
            queue.append({
                "scene_id": result.scene_id,
                "num_review_tags": len(review_tags),
                "blocked": result.blocked_tags,
                "decisions": [
                    {"tag": d.tag_id, "prob": d.probability, "action": d.action, "reason": d.reason}
                    for d in review_tags
                ],
            })

        queue.sort(key=lambda x: len(x.get("blocked", [])), reverse=True)
        return queue
