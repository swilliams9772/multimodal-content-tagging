"""Regional and language calibration sets for cross-market consistency."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CalibrationSample:
    scene_id: str
    region: str
    language: str
    tag_id: str
    human_label: float
    model_prediction: float


@dataclass
class CalibrationSet:
    region: str
    language: str = ""
    samples: list[CalibrationSample] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.samples)


@dataclass
class DriftReport:
    region: str
    tag_id: str
    psi_score: float
    is_drifted: bool
    reference_mean: float
    current_mean: float
    message: str = ""


class CalibrationManager:
    """Manage per-region calibration sets and detect distribution drift."""

    def __init__(
        self,
        regions: list[str] | None = None,
        samples_per_region: int = 200,
        drift_threshold: float = 0.15,
    ):
        self._regions = regions or []
        self._target_size = samples_per_region
        self._drift_threshold = drift_threshold
        self._calibration_sets: dict[str, CalibrationSet] = {}
        self._reference_distributions: dict[str, dict[str, np.ndarray]] = {}

    def add_sample(self, sample: CalibrationSample) -> None:
        key = sample.region
        if key not in self._calibration_sets:
            self._calibration_sets[key] = CalibrationSet(
                region=sample.region, language=sample.language,
            )
        self._calibration_sets[key].samples.append(sample)

    def set_reference_distribution(
        self, region: str, tag_id: str, predictions: np.ndarray
    ) -> None:
        """Store reference prediction distribution for drift detection."""
        if region not in self._reference_distributions:
            self._reference_distributions[region] = {}
        self._reference_distributions[region][tag_id] = predictions.copy()

    def compute_psi(
        self, reference: np.ndarray, current: np.ndarray, bins: int = 10
    ) -> float:
        """Compute Population Stability Index (PSI) between two distributions."""
        eps = 1e-6
        bin_edges = np.linspace(0, 1, bins + 1)
        ref_hist, _ = np.histogram(reference, bins=bin_edges)
        cur_hist, _ = np.histogram(current, bins=bin_edges)

        ref_pct = ref_hist / (ref_hist.sum() + eps) + eps
        cur_pct = cur_hist / (cur_hist.sum() + eps) + eps

        psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
        return float(psi)

    def detect_drift(
        self, region: str, tag_id: str, current_predictions: np.ndarray
    ) -> DriftReport:
        """Check if model predictions have drifted from reference distribution."""
        ref_dist = self._reference_distributions.get(region, {}).get(tag_id)
        if ref_dist is None:
            return DriftReport(
                region=region,
                tag_id=tag_id,
                psi_score=0.0,
                is_drifted=False,
                reference_mean=0.0,
                current_mean=float(current_predictions.mean()),
                message="No reference distribution available",
            )

        psi = self.compute_psi(ref_dist, current_predictions)
        is_drifted = psi > self._drift_threshold

        report = DriftReport(
            region=region,
            tag_id=tag_id,
            psi_score=psi,
            is_drifted=is_drifted,
            reference_mean=float(ref_dist.mean()),
            current_mean=float(current_predictions.mean()),
        )

        if is_drifted:
            report.message = (
                f"Distribution drift detected for {tag_id} in {region}: "
                f"PSI={psi:.4f} > threshold={self._drift_threshold}"
            )
            logger.warning(report.message)

        return report

    def detect_all_drift(
        self, current_predictions: dict[str, dict[str, np.ndarray]]
    ) -> list[DriftReport]:
        """Run drift detection across all regions and tags.

        Args:
            current_predictions: {region: {tag_id: predictions_array}}
        """
        reports = []
        for region, tag_preds in current_predictions.items():
            for tag_id, preds in tag_preds.items():
                report = self.detect_drift(region, tag_id, preds)
                reports.append(report)
        return reports

    def compute_calibration_error(
        self, region: str, tag_id: str | None = None
    ) -> float:
        """Compute Expected Calibration Error (ECE) for a region."""
        cal_set = self._calibration_sets.get(region)
        if not cal_set or not cal_set.samples:
            return 0.0

        samples = cal_set.samples
        if tag_id:
            samples = [s for s in samples if s.tag_id == tag_id]

        if not samples:
            return 0.0

        predictions = np.array([s.model_prediction for s in samples])
        labels = np.array([s.human_label for s in samples])

        n_bins = 10
        bin_edges = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        for i in range(n_bins):
            mask = (predictions >= bin_edges[i]) & (predictions < bin_edges[i + 1])
            if mask.sum() == 0:
                continue
            bin_conf = predictions[mask].mean()
            bin_acc = labels[mask].mean()
            ece += mask.sum() / len(predictions) * abs(bin_acc - bin_conf)

        return float(ece)

    def get_coverage_report(self) -> dict[str, Any]:
        """Report calibration set sizes and coverage gaps."""
        report: dict[str, Any] = {}
        for region in self._regions:
            cal_set = self._calibration_sets.get(region)
            size = cal_set.size if cal_set else 0
            report[region] = {
                "size": size,
                "target": self._target_size,
                "coverage": size / self._target_size if self._target_size > 0 else 0,
                "sufficient": size >= self._target_size,
            }
        return report
