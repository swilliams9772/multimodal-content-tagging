"""Evaluation entry point."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate multimodal content tagger")
    parser.add_argument("--config", type=str, default="configs/model.yaml")
    parser.add_argument("--taxonomy", type=str, default="configs/taxonomy.yaml")
    parser.add_argument("--predictions", type=str, required=False, help="Path to predictions .npz")
    parser.add_argument("--labels", type=str, required=False, help="Path to labels .npz")
    parser.add_argument("--output", type=str, default="outputs/eval_report.json")
    parser.add_argument("--split", type=str, default="test")
    args = parser.parse_args()

    from src.labeling.taxonomy import Taxonomy
    taxonomy = Taxonomy(args.taxonomy)
    tag_names = taxonomy.leaf_tag_names
    logger.info("Evaluating %d tags", len(tag_names))

    if args.predictions and args.labels:
        pred_data = np.load(args.predictions)
        label_data = np.load(args.labels)
        y_prob = pred_data["probabilities"]
        y_true = label_data["labels"]
    else:
        logger.info("No prediction/label files provided. Running demo evaluation with synthetic data.")
        n_samples = 500
        n_tags = len(tag_names)
        y_true = (np.random.rand(n_samples, n_tags) > 0.8).astype(int)
        y_prob = np.clip(y_true + np.random.randn(n_samples, n_tags) * 0.2, 0, 1)

    y_pred = (y_prob >= 0.5).astype(int)

    from src.evaluation.metrics import compute_aggregate_metrics
    from src.evaluation.sliced_eval import SlicedEvaluator
    from src.evaluation.severity_weighting import SeverityWeighter

    logger.info("Computing aggregate metrics...")
    agg = compute_aggregate_metrics(y_true, y_pred, y_prob, tag_names)

    logger.info("Micro-F1: %.4f, Macro-F1: %.4f, mAP: %.4f, ECE: %.4f",
                agg.micro_f1, agg.macro_f1, agg.mean_average_precision, agg.ece)

    logger.info("Computing severity-weighted FP rates...")
    weighter = SeverityWeighter()
    critical = weighter.get_critical_failures(y_true, y_pred, tag_names)
    logger.info("Critical false positive failures: %d tags", len(critical))

    report = {
        "split": args.split,
        "num_samples": len(y_true),
        "num_tags": len(tag_names),
        "micro_f1": agg.micro_f1,
        "macro_f1": agg.macro_f1,
        "weighted_f1": agg.weighted_f1,
        "mean_average_precision": agg.mean_average_precision,
        "ece": agg.ece,
        "per_tag": [
            {"tag": t.tag_id, "f1": t.f1, "precision": t.precision,
             "recall": t.recall, "support": t.support}
            for t in agg.per_tag[:20]
        ],
        "critical_fp": [
            {"tag": r.tag_id, "weighted_fp_rate": r.weighted_fp_rate}
            for r in critical
        ],
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2))
    logger.info("Evaluation report saved to %s", output_path)


if __name__ == "__main__":
    main()
