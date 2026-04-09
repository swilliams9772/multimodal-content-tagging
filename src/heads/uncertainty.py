"""Uncertainty estimation via MC Dropout for human-in-the-loop routing."""

from __future__ import annotations

import torch
import torch.nn as nn


class MCDropoutWrapper(nn.Module):
    """Wrap a classification head with MC Dropout for uncertainty estimation.

    At inference, runs multiple forward passes with dropout enabled to produce
    a distribution over predictions. The variance of this distribution serves
    as a calibrated uncertainty estimate.
    """

    def __init__(
        self,
        head: nn.Module,
        dropout_rate: float = 0.2,
        num_samples: int = 10,
    ):
        super().__init__()
        self.head = head
        self.dropout = nn.Dropout(dropout_rate)
        self.num_samples = num_samples

    def forward(
        self,
        fused_embedding: torch.Tensor,
        targets: torch.Tensor | None = None,
        estimate_uncertainty: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            fused_embedding: (B, D)
            targets: (B, num_tags) optional
            estimate_uncertainty: if True, run MC Dropout sampling

        Returns:
            dict with "logits", "probabilities", and optionally:
              "mean_probabilities", "uncertainty", "prediction_std", "loss"
        """
        if not estimate_uncertainty or self.training:
            return self.head(fused_embedding, targets)

        all_probs = []
        with torch.no_grad():
            for _ in range(self.num_samples):
                dropped = self.dropout(fused_embedding)
                result = self.head(dropped)
                all_probs.append(result["probabilities"])

        probs_stack = torch.stack(all_probs, dim=0)  # (S, B, T)
        mean_probs = probs_stack.mean(dim=0)
        std_probs = probs_stack.std(dim=0)

        predictive_entropy = -(
            mean_probs * torch.log(mean_probs.clamp(min=1e-8))
            + (1 - mean_probs) * torch.log((1 - mean_probs).clamp(min=1e-8))
        )

        base_result = self.head(fused_embedding, targets)
        base_result["mean_probabilities"] = mean_probs
        base_result["prediction_std"] = std_probs
        base_result["uncertainty"] = predictive_entropy
        base_result["uncertainty_score"] = predictive_entropy.mean(dim=-1)

        return base_result


class UncertaintyRouter:
    """Route predictions to human review based on uncertainty thresholds."""

    def __init__(
        self,
        auto_approve_threshold: float = 0.1,
        human_review_threshold: float = 0.3,
    ):
        self.auto_approve = auto_approve_threshold
        self.human_review = human_review_threshold

    def route(
        self,
        uncertainty_scores: torch.Tensor,
        tag_ids: list[str] | None = None,
        sensitive_tag_indices: set[int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Determine routing for each prediction in the batch.

        Returns:
            dict with boolean masks:
              "auto_approve": (B,) — safe to auto-approve
              "human_review": (B,) — needs human review
              "high_confidence": (B,) — very high confidence predictions
        """
        score = uncertainty_scores
        if score.dim() > 1:
            score = score.mean(dim=-1)

        auto_approve = score < self.auto_approve
        human_review = score >= self.human_review
        moderate = ~auto_approve & ~human_review

        if sensitive_tag_indices and uncertainty_scores.dim() > 1:
            sens_indices = list(sensitive_tag_indices)
            sens_uncertainty = uncertainty_scores[:, sens_indices].max(dim=-1).values
            sensitive_review = sens_uncertainty > self.auto_approve
            human_review = human_review | sensitive_review
            auto_approve = auto_approve & ~sensitive_review

        return {
            "auto_approve": auto_approve,
            "human_review": human_review,
            "moderate_confidence": moderate,
        }
