"""Tests for cross-modal fusion transformer."""

from __future__ import annotations

import torch

from src.fusion.cross_modal import CrossModalFusionTransformer
from src.fusion.attention import ModalityGate, CrossAttention, FeedForward


class TestCrossModalFusion:
    def test_forward_all_modalities(self):
        model = CrossModalFusionTransformer(hidden_dim=64, num_layers=2, num_heads=4, ffn_dim=128)
        b = 2
        d = 64
        result = model(
            video_embedding=torch.randn(b, d),
            audio_embedding=torch.randn(b, d),
            text_embedding=torch.randn(b, d),
            metadata_embedding=torch.randn(b, d),
        )
        assert result["fused"].shape == (b, d)
        assert "per_modality" in result
        assert len(result["per_modality"]) == 4

    def test_forward_missing_modality(self):
        model = CrossModalFusionTransformer(hidden_dim=64, num_layers=2, num_heads=4, ffn_dim=128)
        b = 2
        d = 64
        mask = torch.tensor([[True, False, True, True], [True, True, False, True]])
        result = model(
            video_embedding=torch.randn(b, d),
            audio_embedding=None,
            text_embedding=torch.randn(b, d),
            metadata_embedding=torch.randn(b, d),
            modality_mask=mask,
        )
        assert result["fused"].shape == (b, d)

    def test_forward_single_modality(self):
        model = CrossModalFusionTransformer(hidden_dim=64, num_layers=1, num_heads=4, ffn_dim=128)
        b = 1
        d = 64
        result = model(text_embedding=torch.randn(b, d))
        assert result["fused"].shape == (b, d)


class TestModalityGate:
    def test_gate(self):
        gate = ModalityGate(embed_dim=32, num_modalities=4)
        embeddings = [torch.randn(2, 32) for _ in range(4)]
        mask = torch.ones(2, 4, dtype=torch.bool)
        out = gate(embeddings, mask)
        assert out.shape == (2, 32)

    def test_gate_with_missing(self):
        gate = ModalityGate(embed_dim=32, num_modalities=4)
        embeddings = [torch.randn(2, 32) for _ in range(4)]
        mask = torch.tensor([[True, False, True, True], [True, True, True, False]])
        out = gate(embeddings, mask)
        assert out.shape == (2, 32)


class TestCrossAttention:
    def test_cross_attention(self):
        ca = CrossAttention(embed_dim=64, num_heads=4)
        q = torch.randn(2, 4, 64)
        kv = torch.randn(2, 8, 64)
        out = ca(q, kv)
        assert out.shape == (2, 4, 64)


class TestFeedForward:
    def test_feedforward(self):
        ff = FeedForward(64, 128)
        x = torch.randn(2, 10, 64)
        out = ff(x)
        assert out.shape == (2, 10, 64)
