"""Multi-task, multi-label classification head with asymmetric loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AsymmetricLoss(nn.Module):
    """Asymmetric loss for multi-label classification.

    Down-weights easy negatives more aggressively than positives to handle
    the severe class imbalance typical of multi-label tagging.

    Reference: Ridnik et al., "Asymmetric Loss For Multi-Label Classification"
    """

    def __init__(
        self,
        gamma_pos: float = 0.0,
        gamma_neg: float = 4.0,
        clip: float = 0.05,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.clip = clip
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, num_tags) raw logits
            targets: (B, num_tags) binary targets

        Returns:
            scalar loss
        """
        p = torch.sigmoid(logits)
        targets = targets.float()

        p_pos = p
        p_neg = 1 - p

        if self.clip > 0:
            p_neg = (p_neg + self.clip).clamp(max=1.0)

        loss_pos = targets * torch.log(p_pos.clamp(min=1e-8))
        loss_neg = (1 - targets) * torch.log(p_neg.clamp(min=1e-8))

        if self.gamma_pos > 0:
            pt_pos = p_pos * targets + (1 - p_pos) * (1 - targets)
            loss_pos = loss_pos * (1 - pt_pos) ** self.gamma_pos

        if self.gamma_neg > 0:
            pt_neg = p_neg * (1 - targets) + (1 - p_neg) * targets
            loss_neg = loss_neg * (1 - pt_neg) ** self.gamma_neg

        loss = -(loss_pos + loss_neg)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class MultiLabelHead(nn.Module):
    """Multi-task multi-label classification head.

    Produces independent sigmoid predictions for each tag, with optional
    per-task loss weighting.
    """

    def __init__(
        self,
        input_dim: int = 768,
        num_tags: int = 100,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        loss_type: str = "asymmetric",
        gamma_pos: float = 0.0,
        gamma_neg: float = 4.0,
        clip: float = 0.05,
    ):
        super().__init__()
        self.num_tags = num_tags

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_tags),
        )

        if loss_type == "asymmetric":
            self.loss_fn = AsymmetricLoss(gamma_pos, gamma_neg, clip)
        else:
            self.loss_fn = nn.BCEWithLogitsLoss()

        self.tag_weights: torch.Tensor | None = None

    def set_tag_weights(self, weights: torch.Tensor) -> None:
        """Set per-tag loss weights for class imbalance."""
        self.tag_weights = weights

    def forward(
        self,
        fused_embedding: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            fused_embedding: (B, D) fused scene embedding
            targets: (B, num_tags) binary targets (optional, for training)

        Returns:
            dict with "logits", "probabilities", and optionally "loss"
        """
        logits = self.classifier(fused_embedding)
        probs = torch.sigmoid(logits)

        result = {"logits": logits, "probabilities": probs}

        if targets is not None:
            loss = self.loss_fn(logits, targets)
            if self.tag_weights is not None:
                weights = self.tag_weights.to(logits.device)
                per_tag_loss = F.binary_cross_entropy_with_logits(
                    logits, targets, reduction="none"
                )
                loss = (per_tag_loss * weights.unsqueeze(0)).mean()
            result["loss"] = loss

        return result
