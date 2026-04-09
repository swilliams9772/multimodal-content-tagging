"""Audio encoder for prosody, music mood, and sound event features.

Wraps an Audio Spectrogram Transformer (AST) or BEATs backbone with a
projection head for cross-modal fusion.
"""

from __future__ import annotations

import logging
import math

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class AudioPatchEmbedding(nn.Module):
    """Convert mel spectrogram into patch tokens."""

    def __init__(
        self,
        n_mels: int = 128,
        patch_size: tuple[int, int] = (16, 16),
        embed_dim: int = 768,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            1, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, n_mels, T)
        x = self.proj(x)  # (B, D, H', W')
        x = x.flatten(2).transpose(1, 2)  # (B, N_patches, D)
        return self.norm(x)


class AudioEncoder(nn.Module):
    """Scene-level audio encoder.

    Architecture:
        1. Mel spectrogram patch embedding
        2. Positional encoding
        3. Transformer encoder
        4. CLS token pooling
        5. Projection head
    """

    def __init__(
        self,
        n_mels: int = 128,
        projection_dim: int = 768,
        embed_dim: int = 768,
        num_heads: int = 8,
        num_layers: int = 6,
        max_patches: int = 512,
        dropout: float = 0.1,
        pretrained_name: str | None = None,
    ):
        super().__init__()
        self.projection_dim = projection_dim

        if pretrained_name:
            self._init_pretrained(pretrained_name, projection_dim)
        else:
            self._init_from_scratch(
                n_mels, embed_dim, num_heads, num_layers, max_patches, dropout, projection_dim
            )

    def _init_pretrained(self, name: str, projection_dim: int) -> None:
        """Try loading a pretrained audio model via transformers."""
        try:
            from transformers import AutoModel
            self.backbone = AutoModel.from_pretrained(name)
            backbone_dim = self.backbone.config.hidden_size
            self.use_pretrained = True
        except Exception:
            logger.warning("Could not load pretrained %s; using scratch model", name)
            self._init_from_scratch(128, 768, 8, 6, 512, 0.1, projection_dim)
            return

        self.projection = nn.Sequential(
            nn.Linear(backbone_dim, projection_dim),
            nn.GELU(),
            nn.LayerNorm(projection_dim),
            nn.Linear(projection_dim, projection_dim),
        )
        self.use_pretrained = True

    def _init_from_scratch(
        self,
        n_mels: int,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        max_patches: int,
        dropout: float,
        projection_dim: int,
    ) -> None:
        self.use_pretrained = False
        self.patch_embed = AudioPatchEmbedding(n_mels=n_mels, embed_dim=embed_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, max_patches + 1, embed_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.backbone = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.projection = nn.Sequential(
            nn.Linear(embed_dim, projection_dim),
            nn.GELU(),
            nn.LayerNorm(projection_dim),
            nn.Linear(projection_dim, projection_dim),
        )

    def forward(
        self,
        mel_spectrogram: torch.Tensor,
        audio_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode audio mel spectrogram to a scene-level embedding.

        Args:
            mel_spectrogram: (B, 1, n_mels, T) or (B, n_mels, T) log-mel spectrogram
            audio_mask: (B,) boolean mask — True if audio is present

        Returns:
            (B, projection_dim) audio embedding
        """
        if mel_spectrogram.dim() == 3:
            mel_spectrogram = mel_spectrogram.unsqueeze(1)

        if self.use_pretrained:
            outputs = self.backbone(mel_spectrogram)
            if hasattr(outputs, "last_hidden_state"):
                pooled = outputs.last_hidden_state[:, 0]
            else:
                pooled = outputs.mean(dim=1) if outputs.dim() == 3 else outputs
        else:
            x = self.patch_embed(mel_spectrogram)
            b, n, d = x.shape
            cls = self.cls_token.expand(b, -1, -1)
            x = torch.cat([cls, x], dim=1)
            x = x + self.pos_embed[:, : n + 1]
            x = self.backbone(x)
            pooled = self.norm(x[:, 0])

        embedding = self.projection(pooled)

        if audio_mask is not None:
            embedding = embedding * audio_mask.unsqueeze(-1).float()

        return embedding
