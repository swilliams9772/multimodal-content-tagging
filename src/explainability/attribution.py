"""Per-modality attribution scores — explain which modality drove each tag."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass
class ModalityAttribution:
    tag_id: str
    tag_name: str
    video_contribution: float
    audio_contribution: float
    text_contribution: float
    metadata_contribution: float
    dominant_modality: str

    def as_dict(self) -> dict[str, float]:
        return {
            "video": self.video_contribution,
            "audio": self.audio_contribution,
            "text": self.text_contribution,
            "metadata": self.metadata_contribution,
        }


@dataclass
class SceneAttribution:
    scene_id: str
    attributions: list[ModalityAttribution] = field(default_factory=list)


class GradientAttribution:
    """Compute per-modality contribution via gradient-based attribution.

    For each predicted tag, measures how much each modality's embedding
    contributed to the final prediction by computing the gradient of the
    tag logit with respect to each modality embedding.
    """

    MODALITY_NAMES = ["video", "audio", "text", "metadata"]

    @staticmethod
    def compute(
        model: nn.Module,
        video_emb: torch.Tensor,
        audio_emb: torch.Tensor,
        text_emb: torch.Tensor,
        metadata_emb: torch.Tensor,
        tag_indices: list[int] | None = None,
        tag_names: list[str] | None = None,
    ) -> list[ModalityAttribution]:
        """Compute gradient-based modality attribution for each tag.

        All embedding tensors should have requires_grad=True.
        """
        embeddings = {
            "video": video_emb,
            "audio": audio_emb,
            "text": text_emb,
            "metadata": metadata_emb,
        }

        for emb in embeddings.values():
            if emb is not None:
                emb.requires_grad_(True)

        output = model(
            video_embedding=video_emb,
            audio_embedding=audio_emb,
            text_embedding=text_emb,
            metadata_embedding=metadata_emb,
        )

        logits = output.get("logits", output.get("fused"))
        if logits is None:
            return []

        if tag_indices is None:
            tag_indices = list(range(logits.shape[-1]))
        if tag_names is None:
            tag_names = [f"tag_{i}" for i in tag_indices]

        attributions = []
        for idx, tag_idx in enumerate(tag_indices):
            model.zero_grad()
            if logits.dim() == 1:
                logits[tag_idx].backward(retain_graph=True)
            else:
                logits[0, tag_idx].backward(retain_graph=True)

            contributions = {}
            for name, emb in embeddings.items():
                if emb is not None and emb.grad is not None:
                    contrib = float(emb.grad.abs().sum())
                    emb.grad = None
                else:
                    contrib = 0.0
                contributions[name] = contrib

            total = sum(contributions.values()) + 1e-8
            for name in contributions:
                contributions[name] /= total

            dominant = max(contributions, key=contributions.get)
            attributions.append(ModalityAttribution(
                tag_id=f"tag_{tag_idx}",
                tag_name=tag_names[idx] if idx < len(tag_names) else f"tag_{tag_idx}",
                video_contribution=contributions["video"],
                audio_contribution=contributions["audio"],
                text_contribution=contributions["text"],
                metadata_contribution=contributions["metadata"],
                dominant_modality=dominant,
            ))

        return attributions


class AttentionAttribution:
    """Extract modality attribution from fusion transformer attention weights.

    Lighter-weight alternative to gradient attribution — uses the modality
    gate weights directly from the fusion output.
    """

    MODALITY_NAMES = ["video", "audio", "text", "metadata"]

    @staticmethod
    def from_gate_weights(
        gate_weights: torch.Tensor,
        tag_probabilities: torch.Tensor,
        tag_names: list[str] | None = None,
        threshold: float = 0.5,
    ) -> list[ModalityAttribution]:
        """Derive attribution from modality gate weights.

        Args:
            gate_weights: (B, 4) or (4,) modality weights from fusion gate
            tag_probabilities: (B, num_tags) or (num_tags,) predicted probs
            tag_names: tag name strings
            threshold: only attribute tags above this probability
        """
        if gate_weights.dim() > 1:
            gate_weights = gate_weights[0]
        if tag_probabilities.dim() > 1:
            tag_probabilities = tag_probabilities[0]

        gw = gate_weights.detach().cpu().numpy()
        probs = tag_probabilities.detach().cpu().numpy()

        if tag_names is None:
            tag_names = [f"tag_{i}" for i in range(len(probs))]

        attributions = []
        for i, (prob, name) in enumerate(zip(probs, tag_names)):
            if prob < threshold:
                continue
            contributions = dict(zip(AttentionAttribution.MODALITY_NAMES, gw.tolist()))
            dominant = max(contributions, key=contributions.get)
            attributions.append(ModalityAttribution(
                tag_id=f"tag_{i}",
                tag_name=name,
                video_contribution=contributions["video"],
                audio_contribution=contributions["audio"],
                text_contribution=contributions["text"],
                metadata_contribution=contributions["metadata"],
                dominant_modality=dominant,
            ))

        return attributions
