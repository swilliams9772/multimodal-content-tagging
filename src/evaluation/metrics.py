"""Core evaluation metrics: P/R/F1, macro/micro, ECE, hierarchical accuracy."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


@dataclass
class TagMetrics:
    tag_id: str
    precision: float
    recall: float
    f1: float
    support: int
    average_precision: float = 0.0


@dataclass
class AggregateMetrics:
    micro_precision: float = 0.0
    micro_recall: float = 0.0
    micro_f1: float = 0.0
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    macro_f1: float = 0.0
    weighted_f1: float = 0.0
    mean_average_precision: float = 0.0
    ece: float = 0.0
    hierarchical_accuracy: float = 0.0
    per_tag: list[TagMetrics] = field(default_factory=list)


def compute_per_tag_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    tag_names: list[str] | None = None,
    threshold: float = 0.5,
) -> list[TagMetrics]:
    """Compute precision, recall, F1 for each tag.

    Args:
        y_true: (N, T) binary ground truth
        y_pred: (N, T) binary predictions (or probabilities if y_prob is None)
        y_prob: (N, T) predicted probabilities (optional)
        tag_names: list of tag name strings
    """
    n_tags = y_true.shape[1]
    if tag_names is None:
        tag_names = [f"tag_{i}" for i in range(n_tags)]

    if y_prob is None:
        y_prob = y_pred.astype(np.float32)

    if y_pred.dtype == np.float64 or y_pred.dtype == np.float32:
        y_pred = (y_pred >= threshold).astype(int)

    results = []
    for t in range(n_tags):
        support = int(y_true[:, t].sum())
        if support == 0:
            results.append(TagMetrics(
                tag_id=tag_names[t], precision=0.0, recall=0.0, f1=0.0, support=0
            ))
            continue

        p = float(precision_score(y_true[:, t], y_pred[:, t], zero_division=0))
        r = float(recall_score(y_true[:, t], y_pred[:, t], zero_division=0))
        f = float(f1_score(y_true[:, t], y_pred[:, t], zero_division=0))

        try:
            ap = float(average_precision_score(y_true[:, t], y_prob[:, t]))
        except ValueError:
            ap = 0.0

        results.append(TagMetrics(
            tag_id=tag_names[t], precision=p, recall=r, f1=f, support=support,
            average_precision=ap,
        ))

    return results


def compute_aggregate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    tag_names: list[str] | None = None,
    parent_map: dict[int, int] | None = None,
    threshold: float = 0.5,
) -> AggregateMetrics:
    """Compute all aggregate metrics."""
    if y_pred.dtype in (np.float32, np.float64):
        y_pred_bin = (y_pred >= threshold).astype(int)
    else:
        y_pred_bin = y_pred

    if y_prob is None:
        y_prob = y_pred.astype(np.float32)

    per_tag = compute_per_tag_metrics(y_true, y_pred_bin, y_prob, tag_names)

    micro_p, micro_r, micro_f, _ = precision_recall_fscore_support(
        y_true, y_pred_bin, average="micro", zero_division=0
    )
    macro_p, macro_r, macro_f, _ = precision_recall_fscore_support(
        y_true, y_pred_bin, average="macro", zero_division=0
    )
    weighted_f = float(f1_score(y_true, y_pred_bin, average="weighted", zero_division=0))

    aps = [t.average_precision for t in per_tag if t.support > 0]
    map_score = float(np.mean(aps)) if aps else 0.0

    ece = compute_ece(y_true, y_prob)

    hier_acc = 0.0
    if parent_map:
        hier_acc = compute_hierarchical_accuracy(y_true, y_pred_bin, parent_map)

    return AggregateMetrics(
        micro_precision=float(micro_p),
        micro_recall=float(micro_r),
        micro_f1=float(micro_f),
        macro_precision=float(macro_p),
        macro_recall=float(macro_r),
        macro_f1=float(macro_f),
        weighted_f1=weighted_f,
        mean_average_precision=map_score,
        ece=ece,
        hierarchical_accuracy=hier_acc,
        per_tag=per_tag,
    )


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error across all tags."""
    y_true_flat = y_true.flatten()
    y_prob_flat = y_prob.flatten()

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total = len(y_prob_flat)

    for i in range(n_bins):
        mask = (y_prob_flat >= bin_edges[i]) & (y_prob_flat < bin_edges[i + 1])
        if mask.sum() == 0:
            continue
        bin_conf = y_prob_flat[mask].mean()
        bin_acc = y_true_flat[mask].mean()
        ece += mask.sum() / total * abs(bin_acc - bin_conf)

    return float(ece)


def compute_hierarchical_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    parent_map: dict[int, int],
) -> float:
    """Reward partial matches along taxonomy paths.

    A prediction gets partial credit if it matches the parent even
    when it misses the exact child tag.
    """
    n_samples, n_tags = y_true.shape
    total_score = 0.0
    total_count = 0

    for t in range(n_tags):
        for s in range(n_samples):
            if y_true[s, t] == 0 and y_pred[s, t] == 0:
                continue

            total_count += 1
            if y_pred[s, t] == y_true[s, t]:
                total_score += 1.0
            elif t in parent_map:
                parent = parent_map[t]
                if y_pred[s, parent] == y_true[s, parent]:
                    total_score += 0.5

    return total_score / max(total_count, 1)
