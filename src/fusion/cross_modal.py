"""Cross-modal fusion transformer combining all modality embeddings."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.fusion.attention import FusionTransformerLayer, ModalityGate


class CrossModalFusionTransformer(nn.Module):
    """Fuse video, audio, text, and metadata embeddings via a transformer.

    Architecture:
        1. Modality-specific learnable tokens are prepended
        2. All tokens pass through shared transformer layers
        3. Modality gate combines per-modality outputs
        4. Final fused embedding is produced

    Missing modalities are handled via gating (zero contribution).
    """

    MODALITY_NAMES = ["video", "audio", "text", "metadata"]

    def __init__(
        self,
        hidden_dim: int = 768,
        num_layers: int = 4,
        num_heads: int = 8,
        ffn_dim: int = 3072,
        dropout: float = 0.1,
        num_modality_tokens: int = 4,
        use_modality_gate: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_modalities = len(self.MODALITY_NAMES)
        self.num_modality_tokens = num_modality_tokens

        self.modality_tokens = nn.ParameterDict({
            name: nn.Parameter(torch.randn(1, num_modality_tokens, hidden_dim) * 0.02)
            for name in self.MODALITY_NAMES
        })

        self.modality_type_embed = nn.Embedding(self.num_modalities, hidden_dim)

        self.input_projections = nn.ModuleDict({
            name: nn.Linear(hidden_dim, hidden_dim)
            for name in self.MODALITY_NAMES
        })

        self.layers = nn.ModuleList([
            FusionTransformerLayer(hidden_dim, num_heads, ffn_dim, dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(hidden_dim)

        self.use_gate = use_modality_gate
        if use_modality_gate:
            self.gate = ModalityGate(hidden_dim, self.num_modalities)

        self.fusion_cls = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

    def forward(
        self,
        video_embedding: torch.Tensor | None = None,
        audio_embedding: torch.Tensor | None = None,
        text_embedding: torch.Tensor | None = None,
        metadata_embedding: torch.Tensor | None = None,
        modality_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Fuse multimodal embeddings.

        Args:
            video_embedding: (B, D) video scene embedding
            audio_embedding: (B, D) audio scene embedding
            text_embedding: (B, D) text scene embedding
            metadata_embedding: (B, D) metadata embedding
            modality_mask: (B, 4) boolean mask — True if modality present
                           Order: [video, audio, text, metadata]

        Returns:
            dict with keys:
                "fused": (B, D) — fused scene embedding
                "per_modality": dict of (B, D) per-modality outputs
                "gate_weights": (B, 4) modality gate weights (if gate enabled)
        """
        embeddings = {
            "video": video_embedding,
            "audio": audio_embedding,
            "text": text_embedding,
            "metadata": metadata_embedding,
        }

        b = self._infer_batch_size(embeddings)
        device = self._infer_device(embeddings)

        if modality_mask is None:
            modality_mask = torch.ones(b, self.num_modalities, dtype=torch.bool, device=device)
            for i, name in enumerate(self.MODALITY_NAMES):
                if embeddings[name] is None:
                    modality_mask[:, i] = False

        all_tokens = []
        token_modality_ids = []

        cls = self.fusion_cls.expand(b, -1, -1)
        all_tokens.append(cls)
        token_modality_ids.extend([-1] * 1)

        for mod_idx, name in enumerate(self.MODALITY_NAMES):
            emb = embeddings[name]
            mod_tokens = self.modality_tokens[name].expand(b, -1, -1)

            if emb is not None:
                emb_proj = self.input_projections[name](emb.unsqueeze(1))
                mod_tokens = mod_tokens + emb_proj.expand_as(mod_tokens)

            type_emb = self.modality_type_embed(
                torch.tensor(mod_idx, device=device)
            )
            mod_tokens = mod_tokens + type_emb

            mask_val = modality_mask[:, mod_idx].unsqueeze(-1).unsqueeze(-1).float()
            mod_tokens = mod_tokens * mask_val

            all_tokens.append(mod_tokens)
            token_modality_ids.extend([mod_idx] * self.num_modality_tokens)

        x = torch.cat(all_tokens, dim=1)  # (B, 1 + 4*K, D)

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)

        cls_out = x[:, 0]

        per_modality = {}
        offset = 1
        modality_outputs = []
        for mod_idx, name in enumerate(self.MODALITY_NAMES):
            mod_out = x[:, offset: offset + self.num_modality_tokens].mean(dim=1)
            per_modality[name] = mod_out
            modality_outputs.append(mod_out)
            offset += self.num_modality_tokens

        result: dict[str, torch.Tensor] = {"per_modality": per_modality}

        if self.use_gate:
            fused = self.gate(modality_outputs, modality_mask)
            result["fused"] = fused
        else:
            result["fused"] = cls_out

        return result

    def _infer_batch_size(self, embeddings: dict) -> int:
        for emb in embeddings.values():
            if emb is not None:
                return emb.size(0)
        return 1

    def _infer_device(self, embeddings: dict) -> torch.device:
        for emb in embeddings.values():
            if emb is not None:
                return emb.device
        return next(self.parameters()).device
