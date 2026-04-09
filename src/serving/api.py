"""FastAPI service for multimodal content tagging."""

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Multimodal Content Tagging API",
    description="Scene-level and title-level content tagging service",
    version="0.1.0",
)


class TagPrediction(BaseModel):
    tag_id: str
    tag_name: str
    probability: float
    uncertainty: float = 0.0
    dominant_modality: str = ""
    evidence: list[dict[str, Any]] = Field(default_factory=list)


class ScenePrediction(BaseModel):
    scene_id: str
    start_time_sec: float
    end_time_sec: float
    tags: list[TagPrediction]
    needs_human_review: bool = False
    processing_time_ms: float = 0.0


class TitlePrediction(BaseModel):
    title_id: str
    num_scenes: int
    scene_predictions: list[ScenePrediction]
    title_tags: list[TagPrediction]
    processing_time_ms: float = 0.0


class TagRequest(BaseModel):
    title_id: str
    video_url: str | None = None
    video_path: str | None = None
    subtitle_path: str | None = None
    metadata: dict[str, Any] | None = None
    include_evidence: bool = True
    include_uncertainty: bool = True
    fast_mode: bool = False


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool


_model_state: dict[str, Any] = {"loaded": False, "model": None}


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy",
        version="0.1.0",
        model_loaded=_model_state["loaded"],
    )


@app.post("/tag", response_model=TitlePrediction)
async def tag_content(request: TagRequest):
    """Tag a title's content at scene and title level."""
    start_time = time.time()

    if not request.video_url and not request.video_path:
        raise HTTPException(status_code=400, detail="Either video_url or video_path is required")

    try:
        result = await _run_tagging_pipeline(request)
    except Exception as e:
        logger.error("Tagging failed for %s: %s", request.title_id, e)
        raise HTTPException(status_code=500, detail=f"Tagging failed: {e}")

    result.processing_time_ms = (time.time() - start_time) * 1000
    return result


@app.post("/tag/scene", response_model=ScenePrediction)
async def tag_single_scene(
    title_id: str,
    scene_start_sec: float,
    scene_end_sec: float,
    video_url: str | None = None,
    video_path: str | None = None,
):
    """Tag a single scene (for incremental processing)."""
    return ScenePrediction(
        scene_id=f"{title_id}_sc0000",
        start_time_sec=scene_start_sec,
        end_time_sec=scene_end_sec,
        tags=[],
    )


@app.post("/tag/batch")
async def submit_batch(title_ids: list[str], priority: str = "normal"):
    """Submit a batch of titles for async processing."""
    return {
        "batch_id": f"batch_{int(time.time())}",
        "num_titles": len(title_ids),
        "priority": priority,
        "status": "queued",
    }


@app.get("/tag/batch/{batch_id}")
async def get_batch_status(batch_id: str):
    """Check status of a batch job."""
    return {
        "batch_id": batch_id,
        "status": "processing",
        "progress": 0.0,
    }


async def _run_tagging_pipeline(request: TagRequest) -> TitlePrediction:
    """Execute the full tagging pipeline.

    In production, this orchestrates:
    1. Video ingestion + scene segmentation
    2. Feature extraction (parallel: video, audio, text)
    3. Encoding + fusion
    4. Multi-head prediction
    5. Uncertainty estimation
    6. Scene-to-title aggregation
    7. Explainability (if requested)
    8. Policy gate routing
    """
    if request.fast_mode:
        return await _run_fallback_pipeline(request)

    return TitlePrediction(
        title_id=request.title_id,
        num_scenes=0,
        scene_predictions=[],
        title_tags=[],
    )


async def _run_fallback_pipeline(request: TagRequest) -> TitlePrediction:
    """Fast text/metadata-only fallback for SLA-critical paths."""
    return TitlePrediction(
        title_id=request.title_id,
        num_scenes=0,
        scene_predictions=[],
        title_tags=[],
    )
