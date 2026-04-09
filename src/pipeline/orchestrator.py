"""End-to-end pipeline orchestration."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    title_id: str
    scene_results: list[dict[str, Any]] = field(default_factory=list)
    title_tags: dict[str, float] = field(default_factory=dict)
    processing_time_sec: float = 0.0
    stages_timing: dict[str, float] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    used_fallback: bool = False


class PipelineOrchestrator:
    """Orchestrate the full tagging pipeline end-to-end.

    Pipeline stages:
    1. Ingest: load video, extract audio, parse subtitles, load metadata
    2. Segment: detect shots, cluster into scenes
    3. Extract: sample frames, compute audio features, align text (parallel)
    4. Encode: run modality encoders
    5. Fuse: cross-modal fusion
    6. Predict: multi-head classification
    7. Aggregate: scene-to-title
    8. Explain: evidence extraction
    9. Gate: policy routing
    10. Store: persist results
    """

    STAGES = [
        "ingest", "segment", "extract", "encode",
        "fuse", "predict", "aggregate", "explain", "gate", "store",
    ]

    def __init__(self, config: dict | None = None):
        self._config = config or {}
        self._components: dict[str, Any] = {}

    def register_component(self, name: str, component: Any) -> None:
        self._components[name] = component

    async def run(
        self,
        title_id: str,
        video_path: str | None = None,
        video_url: str | None = None,
        subtitle_path: str | None = None,
        metadata: dict | None = None,
        fast_mode: bool = False,
    ) -> PipelineResult:
        """Run the full pipeline for a single title."""
        result = PipelineResult(title_id=title_id)
        start_time = time.time()

        try:
            context = PipelineContext(
                title_id=title_id,
                video_path=video_path,
                video_url=video_url,
                subtitle_path=subtitle_path,
                metadata=metadata or {},
                fast_mode=fast_mode,
            )

            for stage in self.STAGES:
                stage_start = time.time()
                try:
                    context = await self._run_stage(stage, context)
                except Exception as e:
                    logger.error("Stage %s failed for %s: %s", stage, title_id, e)
                    result.errors.append(f"{stage}: {e}")
                    if stage in ("ingest", "segment"):
                        break  # critical failure
                    continue
                result.stages_timing[stage] = time.time() - stage_start

            result.scene_results = context.scene_results
            result.title_tags = context.title_tags
            result.used_fallback = context.used_fallback

        except Exception as e:
            logger.error("Pipeline failed for %s: %s", title_id, e)
            result.errors.append(str(e))

        result.processing_time_sec = time.time() - start_time
        return result

    async def _run_stage(
        self, stage: str, context: PipelineContext
    ) -> PipelineContext:
        handler = getattr(self, f"_stage_{stage}", None)
        if handler:
            return await handler(context)
        return context

    async def _stage_ingest(self, ctx: PipelineContext) -> PipelineContext:
        logger.info("Ingesting content for %s", ctx.title_id)
        return ctx

    async def _stage_segment(self, ctx: PipelineContext) -> PipelineContext:
        logger.info("Segmenting scenes for %s", ctx.title_id)
        return ctx

    async def _stage_extract(self, ctx: PipelineContext) -> PipelineContext:
        logger.info("Extracting features for %s", ctx.title_id)
        return ctx

    async def _stage_encode(self, ctx: PipelineContext) -> PipelineContext:
        logger.info("Encoding modalities for %s", ctx.title_id)
        return ctx

    async def _stage_fuse(self, ctx: PipelineContext) -> PipelineContext:
        logger.info("Fusing modalities for %s", ctx.title_id)
        return ctx

    async def _stage_predict(self, ctx: PipelineContext) -> PipelineContext:
        logger.info("Running prediction for %s", ctx.title_id)
        return ctx

    async def _stage_aggregate(self, ctx: PipelineContext) -> PipelineContext:
        logger.info("Aggregating to title level for %s", ctx.title_id)
        return ctx

    async def _stage_explain(self, ctx: PipelineContext) -> PipelineContext:
        logger.info("Generating explanations for %s", ctx.title_id)
        return ctx

    async def _stage_gate(self, ctx: PipelineContext) -> PipelineContext:
        logger.info("Applying policy gates for %s", ctx.title_id)
        return ctx

    async def _stage_store(self, ctx: PipelineContext) -> PipelineContext:
        logger.info("Storing results for %s", ctx.title_id)
        return ctx


@dataclass
class PipelineContext:
    """Mutable state passed through pipeline stages."""

    title_id: str
    video_path: str | None = None
    video_url: str | None = None
    subtitle_path: str | None = None
    metadata: dict = field(default_factory=dict)
    fast_mode: bool = False
    used_fallback: bool = False

    # populated by stages
    scenes: list[Any] = field(default_factory=list)
    scene_frames: dict[str, Any] = field(default_factory=dict)
    scene_audio: dict[str, Any] = field(default_factory=dict)
    scene_text: dict[str, Any] = field(default_factory=dict)
    scene_embeddings: dict[str, Any] = field(default_factory=dict)
    scene_predictions: dict[str, Any] = field(default_factory=dict)
    scene_results: list[dict[str, Any]] = field(default_factory=list)
    title_tags: dict[str, float] = field(default_factory=dict)
