"""Temporal video encoder for scene-level visual understanding.

Wraps a Vision Transformer backbone (e.g., InternVideo2, ViViT, or timm ViT)
with temporal aggregation and a trainable projection head.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class TemporalPositionalEncoding(nn.Module):
    """Learnable positional encoding for frame sequence positions."""

    def __init__(self, max_frames: int, embed_dim: int):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, max_frames, embed_dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        return x + self.pos_embed[:, : x.size(1)]


class TemporalAggregator(nn.Module):
    """Aggregate frame-level features into a single scene-level embedding."""

    def __init__(self, embed_dim: int, num_heads: int = 8, num_layers: int = 2):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        b = x.size(0)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.transformer(x)
        return self.norm(x[:, 0])


class VideoEncoder(nn.Module):
    """Scene-level video encoder with frozen ViT backbone + temporal aggregation.

    Architecture:
        1. Per-frame ViT backbone (frozen or fine-tuned) -> frame embeddings
        2. Temporal positional encoding
        3. Temporal aggregation transformer -> scene embedding
        4. Projection head -> final embedding
    """

    def __init__(
        self,
        backbone_name: str = "vit_base_patch16_224",
        pretrained: bool = True,
        frozen: bool = True,
        projection_dim: int = 768,
        num_frames: int = 16,
        temporal_layers: int = 2,
        temporal_heads: int = 8,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.projection_dim = projection_dim

        self.backbone = self._build_backbone(backbone_name, pretrained)
        backbone_dim = self._get_backbone_dim()

        if frozen:
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.temporal_pos = TemporalPositionalEncoding(num_frames, backbone_dim)
        self.temporal_agg = TemporalAggregator(
            backbone_dim, num_heads=temporal_heads, num_layers=temporal_layers
        )
        self.projection = nn.Sequential(
            nn.Linear(backbone_dim, projection_dim),
            nn.GELU(),
            nn.LayerNorm(projection_dim),
            nn.Linear(projection_dim, projection_dim),
        )

    def _build_backbone(self, name: str, pretrained: bool) -> nn.Module:
        try:
            import timm
            model = timm.create_model(name, pretrained=pretrained, num_classes=0)
            return model
        except Exception:
            logger.warning("Could not load %s from timm; using a simple ViT stub", name)
            return _VitStub()

    def _get_backbone_dim(self) -> int:
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224)
            try:
                out = self.backbone(dummy)
                return out.shape[-1]
            except Exception:
                return 768

    def forward(
        self,
        frames: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a batch of scene frame sequences.

        Args:
            frames: (B, T, C, H, W) — batch of frame sequences
            frame_mask: (B, T) — optional boolean mask (True = valid frame)

        Returns:
            (B, projection_dim) scene-level embeddings
        """
        b, t, c, h, w = frames.shape

        flat_frames = frames.reshape(b * t, c, h, w)
        with torch.set_grad_enabled(self.backbone.training):
            frame_features = self.backbone(flat_frames)
        frame_features = frame_features.reshape(b, t, -1)

        frame_features = self.temporal_pos(frame_features)

        if frame_mask is not None:
            frame_features = frame_features * frame_mask.unsqueeze(-1).float()

        scene_embedding = self.temporal_agg(frame_features)
        return self.projection(scene_embedding)


class _VitStub(nn.Module):
    """Minimal stub when timm is unavailable."""

    def __init__(self, embed_dim: int = 768):
        super().__init__()
        self.conv = nn.Conv2d(3, embed_dim, kernel_size=16, stride=16)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.pool(x)
        return x.flatten(1)
