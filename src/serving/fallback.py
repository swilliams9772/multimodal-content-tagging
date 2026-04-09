"""Fast fallback model: text/metadata-only for SLA-critical paths."""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class TextMetadataFallbackModel(nn.Module):
    """Lightweight model using only text and metadata for fast inference.

    Used when full multimodal inference exceeds SLA requirements.
    Results are replaced by full multimodal predictions when available.
    """

    def __init__(
        self,
        text_dim: int = 768,
        metadata_dim: int = 768,
        num_tags: int = 100,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.num_tags = num_tags

        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.meta_proj = nn.Linear(metadata_dim, hidden_dim)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_tags),
        )

    def forward(
        self,
        text_embedding: torch.Tensor,
        metadata_embedding: torch.Tensor,
        text_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        text_feat = self.text_proj(text_embedding)
        meta_feat = self.meta_proj(metadata_embedding)

        if text_mask is not None:
            text_feat = text_feat * text_mask.unsqueeze(-1).float()

        combined = torch.cat([text_feat, meta_feat], dim=-1)
        logits = self.classifier(combined)
        probs = torch.sigmoid(logits)

        return {"logits": logits, "probabilities": probs, "is_fallback": True}


class FallbackRouter:
    """Route between full multimodal model and fast fallback."""

    def __init__(
        self,
        sla_timeout_sec: float = 10.0,
        fallback_model: TextMetadataFallbackModel | None = None,
    ):
        self._timeout = sla_timeout_sec
        self._fallback = fallback_model

    @property
    def fallback_available(self) -> bool:
        return self._fallback is not None

    def should_use_fallback(
        self,
        elapsed_sec: float = 0.0,
        video_available: bool = True,
        audio_available: bool = True,
    ) -> bool:
        """Determine if fallback should be used based on timing and availability."""
        if elapsed_sec > self._timeout:
            return True
        if not video_available and not audio_available:
            return True
        return False

    def run_fallback(
        self,
        text_embedding: torch.Tensor,
        metadata_embedding: torch.Tensor,
    ) -> dict[str, Any]:
        if self._fallback is None:
            raise RuntimeError("No fallback model configured")

        with torch.no_grad():
            result = self._fallback(text_embedding, metadata_embedding)

        return {
            "probabilities": result["probabilities"],
            "is_fallback": True,
            "model_type": "text_metadata_only",
        }
