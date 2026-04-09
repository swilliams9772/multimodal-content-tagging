"""Tests for evaluation metrics."""

from __future__ import annotations

import numpy as np

from src.evaluation.metrics import (
    compute_aggregate_metrics,
    compute_ece,
    compute_per_tag_metrics,
)


class TestMetrics:
    def test_per_tag_perfect(self):
        y_true = np.array([[1, 0], [0, 1], [1, 1]])
        y_pred = np.array([[1, 0], [0, 1], [1, 1]])
        results = compute_per_tag_metrics(y_true, y_pred)
        assert len(results) == 2
        for r in results:
            assert r.f1 == 1.0

    def test_per_tag_random(self):
        rng = np.random.RandomState(42)
        y_true = rng.randint(0, 2, (100, 10))
        y_pred = rng.randint(0, 2, (100, 10))
        results = compute_per_tag_metrics(y_true, y_pred)
        assert len(results) == 10

    def test_aggregate_metrics(self):
        rng = np.random.RandomState(42)
        y_true = rng.randint(0, 2, (100, 10))
        y_prob = np.clip(y_true + rng.randn(100, 10) * 0.3, 0, 1)
        y_pred = (y_prob >= 0.5).astype(int)
        agg = compute_aggregate_metrics(y_true, y_pred, y_prob)
        assert 0 <= agg.micro_f1 <= 1
        assert 0 <= agg.macro_f1 <= 1
        assert agg.ece >= 0

    def test_ece(self):
        y_true = np.array([1, 0, 1, 0, 1])
        y_prob = np.array([0.9, 0.1, 0.8, 0.2, 0.7])
        ece = compute_ece(
            y_true.reshape(-1, 1),
            y_prob.reshape(-1, 1),
        )
        assert 0 <= ece <= 1

    def test_aggregate_with_tag_names(self):
        y_true = np.array([[1, 0], [0, 1]])
        y_pred = np.array([[1, 0], [0, 1]])
        agg = compute_aggregate_metrics(y_true, y_pred, tag_names=["tag_a", "tag_b"])
        assert agg.per_tag[0].tag_id == "tag_a"
