"""Active learning query strategies for routing uncertain examples to annotators."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

logger = logging.getLogger(__name__)


class QueryStrategy(str, Enum):
    UNCERTAINTY = "uncertainty"
    DIVERSITY = "diversity"
    UNCERTAINTY_DIVERSITY = "uncertainty_diversity"


@dataclass
class AnnotationCandidate:
    """A scene proposed for human annotation."""

    scene_id: str
    title_id: str
    uncertainty_score: float
    diversity_score: float
    combined_score: float
    uncertain_tags: list[str] = field(default_factory=list)
    reason: str = ""


class ActiveLearner:
    """Select the most informative examples for human annotation."""

    def __init__(
        self,
        strategy: str = "uncertainty_diversity",
        budget_per_round: int = 500,
        min_confidence_for_auto: float = 0.9,
        max_uncertainty_for_skip: float = 0.1,
        diversity_weight: float = 0.3,
    ):
        self._strategy = QueryStrategy(strategy)
        self._budget = budget_per_round
        self._auto_threshold = min_confidence_for_auto
        self._skip_threshold = max_uncertainty_for_skip
        self._diversity_weight = diversity_weight

    def compute_uncertainty(self, tag_probabilities: np.ndarray) -> float:
        """Compute predictive entropy over tag probabilities.

        Args:
            tag_probabilities: (num_tags,) array of predicted probabilities
        """
        p = np.clip(tag_probabilities, 1e-10, 1 - 1e-10)
        entropy = -np.sum(p * np.log(p) + (1 - p) * np.log(1 - p))
        max_entropy = len(p) * np.log(2)
        return float(entropy / max_entropy) if max_entropy > 0 else 0.0

    def compute_diversity_scores(
        self, embeddings: np.ndarray, already_labeled: np.ndarray | None = None
    ) -> np.ndarray:
        """Compute diversity scores using coreset distance to labeled pool.

        Args:
            embeddings: (N, D) embeddings for candidate scenes
            already_labeled: (M, D) embeddings for already-labeled scenes
        """
        if already_labeled is None or len(already_labeled) == 0:
            return np.ones(len(embeddings))

        from scipy.spatial.distance import cdist
        distances = cdist(embeddings, already_labeled, metric="cosine")
        min_distances = distances.min(axis=1)
        max_d = min_distances.max()
        if max_d > 0:
            return min_distances / max_d
        return min_distances

    def select_candidates(
        self,
        scene_ids: list[str],
        title_ids: list[str],
        tag_probabilities: np.ndarray,
        embeddings: np.ndarray | None = None,
        already_labeled_embeddings: np.ndarray | None = None,
    ) -> list[AnnotationCandidate]:
        """Select top candidates for human annotation.

        Args:
            scene_ids: (N,) scene identifiers
            title_ids: (N,) title identifiers
            tag_probabilities: (N, num_tags) predicted probabilities
            embeddings: (N, D) scene embeddings for diversity
            already_labeled_embeddings: (M, D) labeled pool embeddings
        """
        n = len(scene_ids)

        uncertainty_scores = np.array([
            self.compute_uncertainty(tag_probabilities[i]) for i in range(n)
        ])

        if self._strategy == QueryStrategy.UNCERTAINTY:
            combined = uncertainty_scores
            diversity_scores = np.zeros(n)
        elif self._strategy == QueryStrategy.DIVERSITY:
            if embeddings is None:
                raise ValueError("Embeddings required for diversity strategy")
            diversity_scores = self.compute_diversity_scores(embeddings, already_labeled_embeddings)
            combined = diversity_scores
        else:
            if embeddings is not None:
                diversity_scores = self.compute_diversity_scores(
                    embeddings, already_labeled_embeddings
                )
            else:
                diversity_scores = np.zeros(n)
            w = self._diversity_weight
            combined = (1 - w) * uncertainty_scores + w * diversity_scores

        skip_mask = uncertainty_scores < self._skip_threshold
        auto_mask = np.all(tag_probabilities >= self._auto_threshold, axis=1) | np.all(
            tag_probabilities <= (1 - self._auto_threshold), axis=1
        )
        eligible = ~(skip_mask | auto_mask)

        combined[~eligible] = -1.0
        top_indices = np.argsort(combined)[::-1][: self._budget]
        top_indices = [i for i in top_indices if combined[i] > 0]

        candidates = []
        for idx in top_indices:
            uncertain_tags = self._get_uncertain_tags(tag_probabilities[idx])
            candidates.append(AnnotationCandidate(
                scene_id=scene_ids[idx],
                title_id=title_ids[idx],
                uncertainty_score=float(uncertainty_scores[idx]),
                diversity_score=float(diversity_scores[idx]),
                combined_score=float(combined[idx]),
                uncertain_tags=uncertain_tags,
                reason=self._explain_selection(
                    uncertainty_scores[idx], diversity_scores[idx], uncertain_tags
                ),
            ))

        logger.info(
            "Selected %d/%d candidates (strategy=%s, budget=%d)",
            len(candidates), n, self._strategy.value, self._budget,
        )
        return candidates

    def _get_uncertain_tags(
        self, probs: np.ndarray, threshold: float = 0.3
    ) -> list[str]:
        """Tags with probability close to 0.5 (most uncertain)."""
        distances = np.abs(probs - 0.5)
        uncertain_indices = np.where(distances < threshold)[0]
        return [str(i) for i in uncertain_indices]

    def _explain_selection(
        self, uncertainty: float, diversity: float, uncertain_tags: list[str]
    ) -> str:
        parts = [f"uncertainty={uncertainty:.3f}"]
        if diversity > 0:
            parts.append(f"diversity={diversity:.3f}")
        if uncertain_tags:
            parts.append(f"{len(uncertain_tags)} uncertain tags")
        return "; ".join(parts)
