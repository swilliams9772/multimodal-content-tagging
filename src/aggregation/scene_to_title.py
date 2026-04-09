"""Scene-to-title aggregation: derive title-level tags from scene predictions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AggregationMethod(str, Enum):
    ATTENTION_POOL = "attention_pool"
    MAJORITY_VOTE = "majority_vote"
    MAX_SEVERITY = "max_severity"
    MEAN = "mean"
    WEIGHTED_MEAN = "weighted_mean"


@dataclass
class TitleTags:
    title_id: str
    tag_probabilities: dict[str, float] = field(default_factory=dict)
    tag_confidences: dict[str, float] = field(default_factory=dict)
    num_scenes: int = 0
    aggregation_method: str = ""


class AttentionPooling(nn.Module):
    """Learned attention-weighted pooling over scene predictions."""

    def __init__(self, input_dim: int = 768):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.Tanh(),
            nn.Linear(input_dim // 2, 1),
        )

    def forward(
        self,
        scene_embeddings: torch.Tensor,
        scene_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            scene_embeddings: (N_scenes, D) embeddings for one title's scenes
            scene_mask: (N_scenes,) boolean — True for valid scenes

        Returns:
            (D,) title embedding, (N_scenes,) attention weights
        """
        attn_scores = self.attention(scene_embeddings).squeeze(-1)

        if scene_mask is not None:
            attn_scores = attn_scores.masked_fill(~scene_mask, float("-inf"))

        attn_weights = F.softmax(attn_scores, dim=0)
        title_embedding = (scene_embeddings * attn_weights.unsqueeze(-1)).sum(dim=0)
        return title_embedding, attn_weights


class SceneToTitleAggregator:
    """Aggregate scene-level tag predictions to title level.

    Uses different strategies depending on tag type:
    - Safety tags: max-severity (worst-case across scenes)
    - Subjective tags: attention-weighted pooling
    - General tags: confidence-weighted majority voting
    """

    def __init__(
        self,
        safety_tag_indices: set[int] | None = None,
        confidence_threshold: float = 0.5,
        majority_threshold: float = 0.3,
    ):
        self._safety_tags = safety_tag_indices or set()
        self._conf_threshold = confidence_threshold
        self._majority_threshold = majority_threshold

    def aggregate(
        self,
        title_id: str,
        scene_probabilities: np.ndarray,
        scene_confidences: np.ndarray | None = None,
        tag_names: list[str] | None = None,
        method: AggregationMethod = AggregationMethod.WEIGHTED_MEAN,
    ) -> TitleTags:
        """Aggregate scene-level probabilities to title level.

        Args:
            scene_probabilities: (N_scenes, num_tags) probabilities
            scene_confidences: (N_scenes, num_tags) confidence scores
            tag_names: list of tag name strings
            method: aggregation method for non-safety tags
        """
        n_scenes, n_tags = scene_probabilities.shape
        if tag_names is None:
            tag_names = [f"tag_{i}" for i in range(n_tags)]

        if scene_confidences is None:
            scene_confidences = np.ones_like(scene_probabilities)

        title_probs = {}
        title_confs = {}

        for t in range(n_tags):
            probs = scene_probabilities[:, t]
            confs = scene_confidences[:, t]

            if t in self._safety_tags:
                agg_prob = float(probs.max())
                agg_conf = float(confs[probs.argmax()])
            elif method == AggregationMethod.MEAN:
                agg_prob = float(probs.mean())
                agg_conf = float(confs.mean())
            elif method == AggregationMethod.WEIGHTED_MEAN:
                weights = confs / (confs.sum() + 1e-8)
                agg_prob = float((probs * weights).sum())
                agg_conf = float((confs * weights).sum())
            elif method == AggregationMethod.MAJORITY_VOTE:
                positive_ratio = (probs >= self._conf_threshold).mean()
                agg_prob = float(positive_ratio)
                agg_conf = float(confs[probs >= self._conf_threshold].mean()) if positive_ratio > 0 else 0.0
            elif method == AggregationMethod.MAX_SEVERITY:
                agg_prob = float(probs.max())
                agg_conf = float(confs[probs.argmax()])
            else:
                agg_prob = float(probs.mean())
                agg_conf = float(confs.mean())

            title_probs[tag_names[t]] = agg_prob
            title_confs[tag_names[t]] = agg_conf

        return TitleTags(
            title_id=title_id,
            tag_probabilities=title_probs,
            tag_confidences=title_confs,
            num_scenes=n_scenes,
            aggregation_method=method.value,
        )

    def aggregate_with_attention(
        self,
        title_id: str,
        scene_embeddings: torch.Tensor,
        scene_probabilities: torch.Tensor,
        attention_pooling: AttentionPooling,
        tag_names: list[str] | None = None,
    ) -> tuple[TitleTags, torch.Tensor]:
        """Aggregate using learned attention weights.

        Returns:
            TitleTags, attention_weights (N_scenes,)
        """
        title_emb, attn_weights = attention_pooling(scene_embeddings)
        weights_np = attn_weights.detach().cpu().numpy()
        probs_np = scene_probabilities.detach().cpu().numpy()

        n_tags = probs_np.shape[1]
        if tag_names is None:
            tag_names = [f"tag_{i}" for i in range(n_tags)]

        title_probs = {}
        for t in range(n_tags):
            if t in self._safety_tags:
                title_probs[tag_names[t]] = float(probs_np[:, t].max())
            else:
                title_probs[tag_names[t]] = float((probs_np[:, t] * weights_np).sum())

        return TitleTags(
            title_id=title_id,
            tag_probabilities=title_probs,
            num_scenes=len(probs_np),
            aggregation_method="attention_pool",
        ), attn_weights
