"""Business impact metrics: coverage, time saved, launch delay, discovery lift."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CoverageReport:
    total_titles: int
    titles_with_tags: int
    coverage_rate: float
    tags_per_title_mean: float
    tags_per_title_std: float
    coverage_by_domain: dict[str, float]


@dataclass
class EditorialEfficiencyReport:
    avg_time_per_title_before_sec: float
    avg_time_per_title_after_sec: float
    time_saved_pct: float
    auto_approved_pct: float
    human_reviewed_pct: float
    rejected_pct: float


@dataclass
class BusinessImpactReport:
    coverage: CoverageReport
    efficiency: EditorialEfficiencyReport | None = None
    launch_delay_reduction_hours: float = 0.0
    search_quality_lift_pct: float = 0.0
    ctr_lift_pct: float = 0.0


def compute_coverage(
    title_ids: list[str],
    tag_predictions: dict[str, dict[str, float]],
    threshold: float = 0.5,
    domain_tags: dict[str, list[str]] | None = None,
) -> CoverageReport:
    """Compute metadata coverage statistics.

    Args:
        title_ids: all title IDs in the catalog
        tag_predictions: {title_id: {tag_name: probability}}
        threshold: probability threshold for counting a tag as present
        domain_tags: {domain_name: [tag_names]} for domain-level coverage
    """
    total = len(title_ids)
    titles_with_tags = 0
    tags_per_title = []

    for tid in title_ids:
        preds = tag_predictions.get(tid, {})
        active_tags = sum(1 for v in preds.values() if v >= threshold)
        if active_tags > 0:
            titles_with_tags += 1
        tags_per_title.append(active_tags)

    tags_arr = np.array(tags_per_title)

    coverage_by_domain: dict[str, float] = {}
    if domain_tags:
        for domain, tags in domain_tags.items():
            domain_covered = 0
            for tid in title_ids:
                preds = tag_predictions.get(tid, {})
                if any(preds.get(t, 0) >= threshold for t in tags):
                    domain_covered += 1
            coverage_by_domain[domain] = domain_covered / max(total, 1)

    return CoverageReport(
        total_titles=total,
        titles_with_tags=titles_with_tags,
        coverage_rate=titles_with_tags / max(total, 1),
        tags_per_title_mean=float(tags_arr.mean()) if len(tags_arr) > 0 else 0.0,
        tags_per_title_std=float(tags_arr.std()) if len(tags_arr) > 0 else 0.0,
        coverage_by_domain=coverage_by_domain,
    )


def compute_editorial_efficiency(
    auto_approved: int,
    human_reviewed: int,
    rejected: int,
    avg_time_before_sec: float,
    avg_time_after_sec: float,
) -> EditorialEfficiencyReport:
    """Compute editorial time savings."""
    total = auto_approved + human_reviewed + rejected
    return EditorialEfficiencyReport(
        avg_time_per_title_before_sec=avg_time_before_sec,
        avg_time_per_title_after_sec=avg_time_after_sec,
        time_saved_pct=(1 - avg_time_after_sec / max(avg_time_before_sec, 1)) * 100,
        auto_approved_pct=auto_approved / max(total, 1) * 100,
        human_reviewed_pct=human_reviewed / max(total, 1) * 100,
        rejected_pct=rejected / max(total, 1) * 100,
    )


def compute_business_impact(
    coverage: CoverageReport,
    efficiency: EditorialEfficiencyReport | None = None,
    launch_delay_before_hours: float = 0.0,
    launch_delay_after_hours: float = 0.0,
    search_quality_before: float = 0.0,
    search_quality_after: float = 0.0,
    ctr_before: float = 0.0,
    ctr_after: float = 0.0,
) -> BusinessImpactReport:
    """Compute aggregate business impact."""
    delay_reduction = launch_delay_before_hours - launch_delay_after_hours
    search_lift = (
        (search_quality_after - search_quality_before) / max(search_quality_before, 1e-8) * 100
    )
    ctr_lift = (ctr_after - ctr_before) / max(ctr_before, 1e-8) * 100

    return BusinessImpactReport(
        coverage=coverage,
        efficiency=efficiency,
        launch_delay_reduction_hours=delay_reduction,
        search_quality_lift_pct=search_lift,
        ctr_lift_pct=ctr_lift,
    )
