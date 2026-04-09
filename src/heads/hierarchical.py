"""Hierarchical classifier aligned to the tag taxonomy tree."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HierarchicalHead(nn.Module):
    """Taxonomy-aligned hierarchical classification head.

    Parent predictions gate child predictions, ensuring that a child tag
    cannot be predicted positive unless its parent is also positive.

    The taxonomy tree structure is encoded as a mapping from each tag index
    to its parent tag index.
    """

    def __init__(
        self,
        input_dim: int = 768,
        num_tags: int = 100,
        parent_map: dict[int, int] | None = None,
        level_dims: list[int] | None = None,
        parent_threshold: float = 0.5,
        enforce_hierarchy: bool = True,
    ):
        super().__init__()
        self.num_tags = num_tags
        self.parent_map = parent_map or {}
        self.parent_threshold = parent_threshold
        self.enforce_hierarchy = enforce_hierarchy

        self.root_indices: list[int] = []
        self.child_indices: list[int] = []
        self._build_hierarchy()

        self.classifiers = nn.ModuleDict()
        levels = self._get_levels()
        for level_name, tag_indices in levels.items():
            n = len(tag_indices)
            if n > 0:
                self.classifiers[level_name] = nn.Sequential(
                    nn.Linear(input_dim, input_dim // 2),
                    nn.GELU(),
                    nn.LayerNorm(input_dim // 2),
                    nn.Linear(input_dim // 2, n),
                )

        self.full_classifier = nn.Linear(input_dim, num_tags)

    def _build_hierarchy(self) -> None:
        children = set(self.parent_map.keys())
        all_tags = set(range(self.num_tags))
        self.root_indices = sorted(all_tags - children)
        self.child_indices = sorted(children)

    def _get_levels(self) -> dict[str, list[int]]:
        """Group tag indices by depth in the hierarchy."""
        levels: dict[str, list[int]] = {"level_0": self.root_indices}
        child_depth: dict[int, int] = {}

        def get_depth(idx: int) -> int:
            if idx in child_depth:
                return child_depth[idx]
            if idx not in self.parent_map:
                return 0
            d = get_depth(self.parent_map[idx]) + 1
            child_depth[idx] = d
            return d

        for idx in range(self.num_tags):
            d = get_depth(idx)
            key = f"level_{d}"
            if key not in levels:
                levels[key] = []
            if idx not in self.root_indices or d == 0:
                pass
            if d > 0:
                levels[key].append(idx)

        return levels

    def forward(
        self,
        fused_embedding: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            fused_embedding: (B, D) fused scene embedding
            targets: (B, num_tags) binary targets

        Returns:
            dict with "logits", "probabilities", and optionally "loss"
        """
        logits = self.full_classifier(fused_embedding)
        raw_probs = torch.sigmoid(logits)

        if self.enforce_hierarchy and self.parent_map:
            probs = self._apply_hierarchy(raw_probs)
        else:
            probs = raw_probs

        result = {"logits": logits, "probabilities": probs, "raw_probabilities": raw_probs}

        if targets is not None:
            loss = F.binary_cross_entropy_with_logits(logits, targets)

            if self.enforce_hierarchy and self.parent_map:
                hierarchy_penalty = self._hierarchy_consistency_loss(raw_probs, targets)
                loss = loss + 0.1 * hierarchy_penalty

            result["loss"] = loss

        return result

    def _apply_hierarchy(self, probs: torch.Tensor) -> torch.Tensor:
        """Gate child probabilities by parent probabilities."""
        gated = probs.clone()
        for child_idx, parent_idx in self.parent_map.items():
            parent_prob = gated[:, parent_idx]
            parent_gate = (parent_prob > self.parent_threshold).float()
            gated[:, child_idx] = gated[:, child_idx] * parent_gate
        return gated

    def _hierarchy_consistency_loss(
        self, probs: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Penalize cases where child is positive but parent is negative."""
        penalty = torch.tensor(0.0, device=probs.device)
        count = 0
        for child_idx, parent_idx in self.parent_map.items():
            child_prob = probs[:, child_idx]
            parent_prob = probs[:, parent_idx]
            violation = F.relu(child_prob - parent_prob)
            penalty = penalty + violation.mean()
            count += 1
        return penalty / max(count, 1)
