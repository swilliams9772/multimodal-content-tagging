"""Specialist heads for sensitive domains: violence, intimacy, policy-risk.

Uses contrastive multimodal embeddings for higher precision on these
critical classification tasks.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    """Supervised contrastive loss for sensitive tag classification.

    Pulls together embeddings with the same label and pushes apart
    embeddings with different labels.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            embeddings: (B, D) L2-normalized embeddings
            labels: (B,) integer class labels

        Returns:
            scalar contrastive loss
        """
        b = embeddings.size(0)
        if b < 2:
            return torch.tensor(0.0, device=embeddings.device)

        sim = torch.matmul(embeddings, embeddings.T) / self.temperature
        mask = labels.unsqueeze(0) == labels.unsqueeze(1)
        mask.fill_diagonal_(False)

        if mask.sum() == 0:
            return torch.tensor(0.0, device=embeddings.device)

        exp_sim = torch.exp(sim)
        exp_sim.fill_diagonal_(0)

        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-8))
        mean_log_prob = (log_prob * mask.float()).sum(dim=1) / mask.float().sum(dim=1).clamp(min=1)

        return -mean_log_prob.mean()


class SensitiveDomainHead(nn.Module):
    """Specialist binary classifier for a single sensitive domain.

    Combines a classification loss with a contrastive embedding loss
    to learn more discriminative representations for sensitive content.
    """

    def __init__(
        self,
        input_dim: int = 768,
        num_classes: int = 2,
        hidden_dim: int = 256,
        contrastive_dim: int = 128,
        contrastive_weight: float = 0.3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.contrastive_weight = contrastive_weight

        self.feature_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )

        self.classifier = nn.Linear(hidden_dim, num_classes)

        self.contrastive_proj = nn.Sequential(
            nn.Linear(hidden_dim, contrastive_dim),
            nn.GELU(),
            nn.Linear(contrastive_dim, contrastive_dim),
        )
        self.contrastive_loss = ContrastiveLoss()

    def forward(
        self,
        fused_embedding: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            fused_embedding: (B, D)
            targets: (B,) integer class labels or (B, num_classes) one-hot

        Returns:
            dict with "logits", "probabilities", "features", and optionally "loss"
        """
        features = self.feature_net(fused_embedding)
        logits = self.classifier(features)
        probs = F.softmax(logits, dim=-1)

        contrastive_embed = self.contrastive_proj(features)
        contrastive_embed = F.normalize(contrastive_embed, p=2, dim=-1)

        result = {
            "logits": logits,
            "probabilities": probs,
            "features": features,
            "contrastive_embedding": contrastive_embed,
        }

        if targets is not None:
            if targets.dim() > 1:
                targets_int = targets.argmax(dim=-1)
            else:
                targets_int = targets.long()

            cls_loss = F.cross_entropy(logits, targets_int)
            con_loss = self.contrastive_loss(contrastive_embed, targets_int)
            result["loss"] = cls_loss + self.contrastive_weight * con_loss
            result["classification_loss"] = cls_loss
            result["contrastive_loss"] = con_loss

        return result


class SensitiveHeadEnsemble(nn.Module):
    """Ensemble of specialist heads for all sensitive domains."""

    def __init__(
        self,
        input_dim: int = 768,
        domains: list[str] | None = None,
        num_classes_per_domain: dict[str, int] | None = None,
        contrastive_weight: float = 0.3,
    ):
        super().__init__()
        self.domains = domains or ["violence", "intimacy", "policy_risk"]
        default_classes = {d: 2 for d in self.domains}
        num_classes = num_classes_per_domain or default_classes

        self.heads = nn.ModuleDict({
            domain: SensitiveDomainHead(
                input_dim=input_dim,
                num_classes=num_classes.get(domain, 2),
                contrastive_weight=contrastive_weight,
            )
            for domain in self.domains
        })

    def forward(
        self,
        fused_embedding: torch.Tensor,
        targets: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, dict[str, torch.Tensor]]:
        """
        Args:
            fused_embedding: (B, D)
            targets: {domain_name: (B,) labels}

        Returns:
            {domain_name: head_output_dict}
        """
        results = {}
        total_loss = torch.tensor(0.0, device=fused_embedding.device)
        n_losses = 0

        for domain in self.domains:
            domain_targets = targets.get(domain) if targets else None
            results[domain] = self.heads[domain](fused_embedding, domain_targets)
            if "loss" in results[domain]:
                total_loss = total_loss + results[domain]["loss"]
                n_losses += 1

        if n_losses > 0:
            results["total_loss"] = total_loss / n_losses

        return results
