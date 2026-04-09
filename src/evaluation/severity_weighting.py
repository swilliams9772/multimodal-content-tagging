"""False-positive severity weighting for sensitive tags."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SeverityWeightedResult:
    tag_id: str
    raw_fp_rate: float
    weighted_fp_rate: float
    severity_weight: float
    num_false_positives: int
    num_samples: int


class SeverityWeighter:
    """Weight false positives by business severity.

    A false "violence" tag on kids content is catastrophic,
    while a false "tense" tag is low-cost.
    """

    DEFAULT_WEIGHTS = {
        "violence_level.severity.graphic": 10.0,
        "violence_level.severity.extreme": 10.0,
        "violence_level.severity.moderate": 5.0,
        "intimacy_level.severity.explicit": 10.0,
        "intimacy_level.severity.moderate": 5.0,
        "brand_safety.risk.high_risk": 8.0,
        "brand_safety.risk.restricted": 10.0,
        "brand_safety.flags.drug_use": 7.0,
        "brand_safety.flags.hate_speech": 10.0,
        "brand_safety.flags.self_harm": 10.0,
        "localization_sensitive.cultural.taboo_by_region": 6.0,
    }

    def __init__(
        self,
        severity_weights: dict[str, float] | None = None,
        default_weight: float = 1.0,
    ):
        self._weights = severity_weights or self.DEFAULT_WEIGHTS
        self._default = default_weight

    def get_weight(self, tag_id: str) -> float:
        return self._weights.get(tag_id, self._default)

    def compute_weighted_fp_rate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        tag_names: list[str],
    ) -> list[SeverityWeightedResult]:
        """Compute severity-weighted false positive rates.

        Args:
            y_true: (N, T) binary ground truth
            y_pred: (N, T) binary predictions
            tag_names: tag identifier strings
        """
        results = []
        n_samples = y_true.shape[0]

        for t, tag_id in enumerate(tag_names):
            fp = ((y_pred[:, t] == 1) & (y_true[:, t] == 0)).sum()
            negatives = (y_true[:, t] == 0).sum()
            raw_rate = float(fp / max(negatives, 1))
            weight = self.get_weight(tag_id)

            results.append(SeverityWeightedResult(
                tag_id=tag_id,
                raw_fp_rate=raw_rate,
                weighted_fp_rate=raw_rate * weight,
                severity_weight=weight,
                num_false_positives=int(fp),
                num_samples=n_samples,
            ))

        return results

    def compute_aggregate_severity_score(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        tag_names: list[str],
    ) -> float:
        """Single aggregate score: weighted sum of false positive rates."""
        per_tag = self.compute_weighted_fp_rate(y_true, y_pred, tag_names)
        total_weighted = sum(r.weighted_fp_rate for r in per_tag)
        return total_weighted / max(len(per_tag), 1)

    def get_critical_failures(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        tag_names: list[str],
        threshold: float = 0.01,
    ) -> list[SeverityWeightedResult]:
        """Return tags where weighted FP rate exceeds threshold."""
        results = self.compute_weighted_fp_rate(y_true, y_pred, tag_names)
        return [r for r in results if r.weighted_fp_rate > threshold]
