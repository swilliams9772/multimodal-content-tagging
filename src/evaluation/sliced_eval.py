"""Sliced evaluation: metrics by language, region, genre, and label frequency."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.evaluation.metrics import AggregateMetrics, compute_aggregate_metrics


@dataclass
class SliceResult:
    slice_name: str
    slice_value: str
    num_samples: int
    metrics: AggregateMetrics


@dataclass
class SlicedEvalReport:
    overall: AggregateMetrics | None = None
    slices: list[SliceResult] = field(default_factory=list)

    def worst_slices(self, metric: str = "macro_f1", n: int = 5) -> list[SliceResult]:
        return sorted(self.slices, key=lambda s: getattr(s.metrics, metric, 0))[:n]

    def best_slices(self, metric: str = "macro_f1", n: int = 5) -> list[SliceResult]:
        return sorted(self.slices, key=lambda s: -getattr(s.metrics, metric, 0))[:n]


class SlicedEvaluator:
    """Compute metrics across data slices for fairness and quality analysis."""

    def __init__(self, tag_names: list[str] | None = None):
        self._tag_names = tag_names

    def evaluate_by_slice(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray | None = None,
        slice_labels: np.ndarray | None = None,
        slice_name: str = "slice",
    ) -> SlicedEvalReport:
        """Evaluate metrics for each unique value in slice_labels.

        Args:
            y_true: (N, T)
            y_pred: (N, T)
            y_prob: (N, T) optional
            slice_labels: (N,) categorical labels for slicing
            slice_name: name of the slice dimension
        """
        overall = compute_aggregate_metrics(y_true, y_pred, y_prob, self._tag_names)
        report = SlicedEvalReport(overall=overall)

        if slice_labels is None:
            return report

        unique_vals = np.unique(slice_labels)
        for val in unique_vals:
            mask = slice_labels == val
            n = int(mask.sum())
            if n == 0:
                continue
            slice_metrics = compute_aggregate_metrics(
                y_true[mask], y_pred[mask],
                y_prob[mask] if y_prob is not None else None,
                self._tag_names,
            )
            report.slices.append(SliceResult(
                slice_name=slice_name,
                slice_value=str(val),
                num_samples=n,
                metrics=slice_metrics,
            ))

        return report

    def evaluate_by_frequency_bucket(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray | None = None,
        buckets: dict[str, tuple[int, int]] | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Evaluate per-tag metrics grouped by label frequency.

        Args:
            buckets: {bucket_name: (min_support, max_support)}
        """
        if buckets is None:
            buckets = {
                "head": (100, float("inf")),
                "torso": (20, 99),
                "tail": (1, 19),
                "zero": (0, 0),
            }

        tag_support = y_true.sum(axis=0)
        n_tags = y_true.shape[1]
        tag_names = self._tag_names or [f"tag_{i}" for i in range(n_tags)]

        results: dict[str, list[dict[str, Any]]] = {}
        for bucket_name, (min_s, max_s) in buckets.items():
            bucket_tags = []
            for t in range(n_tags):
                s = int(tag_support[t])
                if min_s <= s <= max_s:
                    from src.evaluation.metrics import compute_per_tag_metrics
                    tag_metrics = compute_per_tag_metrics(
                        y_true[:, t:t+1], y_pred[:, t:t+1],
                        y_prob[:, t:t+1] if y_prob is not None else None,
                        [tag_names[t]],
                    )
                    if tag_metrics:
                        m = tag_metrics[0]
                        bucket_tags.append({
                            "tag": m.tag_id, "f1": m.f1, "precision": m.precision,
                            "recall": m.recall, "support": m.support,
                        })
            results[bucket_name] = bucket_tags

        return results
