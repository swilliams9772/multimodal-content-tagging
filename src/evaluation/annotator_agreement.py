"""Compare inter-annotator agreement with model-annotator agreement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AgreementComparison:
    tag_id: str
    human_agreement: float
    model_agreement: float
    delta: float  # model - human; negative = model disagrees more
    flag: bool  # True if model is significantly worse than humans


class AnnotatorAgreementAnalyzer:
    """Compare model predictions against human annotator agreement baselines."""

    def __init__(self, agreement_gap_threshold: float = 0.1):
        self._threshold = agreement_gap_threshold

    def compute_human_agreement(
        self,
        annotations: np.ndarray,
    ) -> float:
        """Compute pairwise agreement among annotators.

        Args:
            annotations: (N_annotators, N_items) binary labels
        """
        n = annotations.shape[0]
        if n < 2:
            return 1.0

        agreements = []
        for i in range(n):
            for j in range(i + 1, n):
                agreement = (annotations[i] == annotations[j]).mean()
                agreements.append(agreement)

        return float(np.mean(agreements))

    def compute_model_agreement(
        self,
        model_preds: np.ndarray,
        human_labels: np.ndarray,
    ) -> float:
        """Compute agreement between model and each human annotator.

        Args:
            model_preds: (N_items,) binary model predictions
            human_labels: (N_annotators, N_items) binary labels
        """
        agreements = []
        for i in range(human_labels.shape[0]):
            agreement = (model_preds == human_labels[i]).mean()
            agreements.append(agreement)
        return float(np.mean(agreements))

    def compare(
        self,
        tag_id: str,
        model_preds: np.ndarray,
        human_annotations: np.ndarray,
    ) -> AgreementComparison:
        """Compare model vs human agreement for a single tag."""
        human_agr = self.compute_human_agreement(human_annotations)
        model_agr = self.compute_model_agreement(model_preds, human_annotations)
        delta = model_agr - human_agr
        flag = delta < -self._threshold

        return AgreementComparison(
            tag_id=tag_id,
            human_agreement=human_agr,
            model_agreement=model_agr,
            delta=delta,
            flag=flag,
        )

    def compare_all_tags(
        self,
        tag_ids: list[str],
        model_preds: np.ndarray,
        human_annotations: dict[str, np.ndarray],
    ) -> list[AgreementComparison]:
        """Compare across all tags.

        Args:
            model_preds: (N_items, N_tags) model predictions
            human_annotations: {tag_id: (N_annotators, N_items)}
        """
        results = []
        for t, tag_id in enumerate(tag_ids):
            if tag_id not in human_annotations:
                continue
            comparison = self.compare(
                tag_id,
                model_preds[:, t],
                human_annotations[tag_id],
            )
            results.append(comparison)

        return results

    def get_flagged_tags(
        self, comparisons: list[AgreementComparison]
    ) -> list[AgreementComparison]:
        """Return tags where model disagrees more than humans do."""
        return [c for c in comparisons if c.flag]
