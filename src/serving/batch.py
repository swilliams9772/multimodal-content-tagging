"""Batch inference pipeline for processing catalog at scale."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class Priority(str, Enum):
    URGENT = "urgent"
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"


@dataclass
class BatchJob:
    job_id: str
    title_ids: list[str]
    priority: Priority = Priority.NORMAL
    status: str = "queued"
    submitted_at: float = 0.0
    started_at: float = 0.0
    completed_at: float = 0.0
    results: dict[str, Any] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def progress(self) -> float:
        total = len(self.title_ids)
        done = len(self.results) + len(self.errors)
        return done / max(total, 1)


class BatchProcessor:
    """Process batches of titles with priority queue management.

    Near-launch titles get higher priority for faster processing.
    """

    def __init__(
        self,
        max_batch_size: int = 32,
        max_concurrent: int = 4,
        near_launch_priority_hours: float = 72,
    ):
        self._max_batch = max_batch_size
        self._max_concurrent = max_concurrent
        self._near_launch_hours = near_launch_priority_hours
        self._queue: list[BatchJob] = []
        self._active: dict[str, BatchJob] = {}
        self._completed: dict[str, BatchJob] = {}

    def submit(
        self,
        title_ids: list[str],
        priority: Priority = Priority.NORMAL,
        launch_times: dict[str, float] | None = None,
    ) -> BatchJob:
        """Submit a batch of titles for processing."""
        job_id = f"batch_{int(time.time())}_{len(self._queue)}"
        effective_priority = priority

        if launch_times:
            now = time.time()
            for tid in title_ids:
                launch_time = launch_times.get(tid, float("inf"))
                hours_to_launch = (launch_time - now) / 3600
                if hours_to_launch <= self._near_launch_hours:
                    effective_priority = Priority.URGENT
                    break

        job = BatchJob(
            job_id=job_id,
            title_ids=title_ids,
            priority=effective_priority,
            submitted_at=time.time(),
        )
        self._queue.append(job)
        self._queue.sort(key=lambda j: list(Priority).index(j.priority))

        logger.info("Submitted batch %s: %d titles, priority=%s",
                     job_id, len(title_ids), effective_priority.value)
        return job

    def get_next_batch(self) -> BatchJob | None:
        """Get the next highest-priority batch to process."""
        if not self._queue:
            return None
        if len(self._active) >= self._max_concurrent:
            return None

        job = self._queue.pop(0)
        job.status = "processing"
        job.started_at = time.time()
        self._active[job.job_id] = job
        return job

    def complete_title(
        self, job_id: str, title_id: str, result: Any
    ) -> None:
        job = self._active.get(job_id)
        if not job:
            return
        job.results[title_id] = result

        if job.progress >= 1.0:
            job.status = "completed"
            job.completed_at = time.time()
            self._completed[job_id] = job
            del self._active[job_id]

    def report_error(self, job_id: str, title_id: str, error: str) -> None:
        job = self._active.get(job_id)
        if not job:
            return
        job.errors[title_id] = error

        if job.progress >= 1.0:
            job.status = "completed_with_errors"
            job.completed_at = time.time()
            self._completed[job_id] = job
            del self._active[job_id]

    def get_status(self, job_id: str) -> dict[str, Any]:
        for store in [self._active, self._completed]:
            if job_id in store:
                job = store[job_id]
                return {
                    "job_id": job.job_id,
                    "status": job.status,
                    "progress": job.progress,
                    "total": len(job.title_ids),
                    "completed": len(job.results),
                    "errors": len(job.errors),
                }
        for i, job in enumerate(self._queue):
            if job.job_id == job_id:
                return {
                    "job_id": job.job_id,
                    "status": "queued",
                    "queue_position": i,
                    "total": len(job.title_ids),
                }
        return {"job_id": job_id, "status": "not_found"}
