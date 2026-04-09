"""Tests for multi-label classification head."""

from __future__ import annotations

import torch

from src.heads.multi_label import MultiLabelHead, AsymmetricLoss


class TestMultiLabelHead:
    def test_forward_no_targets(self):
        head = MultiLabelHead(input_dim=64, num_tags=20, hidden_dim=32)
        out = head(torch.randn(4, 64))
        assert out["logits"].shape == (4, 20)
        assert out["probabilities"].shape == (4, 20)
        assert "loss" not in out

    def test_forward_with_targets(self):
        head = MultiLabelHead(input_dim=64, num_tags=20, hidden_dim=32)
        targets = (torch.rand(4, 20) > 0.7).float()
        out = head(torch.randn(4, 64), targets)
        assert "loss" in out
        assert out["loss"].dim() == 0
        assert out["loss"].item() >= 0

    def test_probabilities_range(self):
        head = MultiLabelHead(input_dim=64, num_tags=10, hidden_dim=32)
        out = head(torch.randn(2, 64))
        assert (out["probabilities"] >= 0).all()
        assert (out["probabilities"] <= 1).all()


class TestAsymmetricLoss:
    def test_loss_positive(self):
        loss_fn = AsymmetricLoss()
        logits = torch.randn(4, 10)
        targets = (torch.rand(4, 10) > 0.5).float()
        loss = loss_fn(logits, targets)
        assert loss.item() >= 0

    def test_loss_all_zeros(self):
        loss_fn = AsymmetricLoss()
        logits = torch.randn(4, 10)
        targets = torch.zeros(4, 10)
        loss = loss_fn(logits, targets)
        assert loss.item() >= 0
