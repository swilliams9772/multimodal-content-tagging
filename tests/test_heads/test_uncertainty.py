"""Tests for uncertainty estimation."""

from __future__ import annotations

import torch

from src.heads.multi_label import MultiLabelHead
from src.heads.uncertainty import MCDropoutWrapper, UncertaintyRouter


class TestMCDropout:
    def test_training_mode(self):
        head = MultiLabelHead(input_dim=64, num_tags=10, hidden_dim=32)
        mc = MCDropoutWrapper(head, num_samples=5)
        mc.train()
        out = mc(torch.randn(2, 64), estimate_uncertainty=True)
        assert out["logits"].shape == (2, 10)

    def test_uncertainty_estimation(self):
        head = MultiLabelHead(input_dim=64, num_tags=10, hidden_dim=32)
        mc = MCDropoutWrapper(head, num_samples=5)
        mc.eval()
        out = mc(torch.randn(2, 64), estimate_uncertainty=True)
        assert "mean_probabilities" in out
        assert "prediction_std" in out
        assert "uncertainty" in out
        assert out["mean_probabilities"].shape == (2, 10)
        assert out["uncertainty_score"].shape == (2,)


class TestUncertaintyRouter:
    def test_routing(self):
        router = UncertaintyRouter(auto_approve_threshold=0.1, human_review_threshold=0.3)
        scores = torch.tensor([0.05, 0.15, 0.4, 0.8])
        result = router.route(scores)
        assert result["auto_approve"][0].item()
        assert result["human_review"][2].item() or result["human_review"][3].item()
