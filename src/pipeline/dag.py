"""DAG definition for parallel feature extraction."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine

logger = logging.getLogger(__name__)


@dataclass
class DAGNode:
    """A single node in the execution DAG."""

    name: str
    func: Callable[..., Coroutine] | Callable[..., Any]
    dependencies: list[str] = field(default_factory=list)
    timeout_sec: float = 300.0
    optional: bool = False

    # runtime state
    status: str = "pending"
    result: Any = None
    error: str = ""
    elapsed_sec: float = 0.0


class ExecutionDAG:
    """Directed acyclic graph for orchestrating parallel pipeline stages.

    Independent feature extractions (video, audio, text) run in parallel.
    Dependent stages wait for their prerequisites.
    """

    def __init__(self):
        self._nodes: dict[str, DAGNode] = {}

    def add_node(
        self,
        name: str,
        func: Callable,
        dependencies: list[str] | None = None,
        timeout_sec: float = 300.0,
        optional: bool = False,
    ) -> None:
        self._nodes[name] = DAGNode(
            name=name,
            func=func,
            dependencies=dependencies or [],
            timeout_sec=timeout_sec,
            optional=optional,
        )

    def get_execution_order(self) -> list[list[str]]:
        """Return nodes grouped into parallel execution levels."""
        remaining = set(self._nodes.keys())
        completed: set[str] = set()
        levels: list[list[str]] = []

        while remaining:
            ready = [
                name for name in remaining
                if all(dep in completed for dep in self._nodes[name].dependencies)
            ]
            if not ready:
                unresolved = remaining - completed
                raise ValueError(f"Circular dependency detected: {unresolved}")
            levels.append(ready)
            completed.update(ready)
            remaining -= set(ready)

        return levels

    async def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        """Execute the DAG, running independent nodes in parallel.

        Args:
            context: shared mutable state dictionary

        Returns:
            Updated context with results from all nodes.
        """
        levels = self.get_execution_order()
        results: dict[str, Any] = {}

        for level in levels:
            tasks = []
            for name in level:
                node = self._nodes[name]
                tasks.append(self._execute_node(node, context, results))

            await asyncio.gather(*tasks)

            for name in level:
                node = self._nodes[name]
                if node.result is not None:
                    results[name] = node.result
                    context[name] = node.result

        return results

    async def _execute_node(
        self,
        node: DAGNode,
        context: dict[str, Any],
        results: dict[str, Any],
    ) -> None:
        start = time.time()
        try:
            dep_results = {dep: results.get(dep) for dep in node.dependencies}

            if asyncio.iscoroutinefunction(node.func):
                node.result = await asyncio.wait_for(
                    node.func(context, dep_results),
                    timeout=node.timeout_sec,
                )
            else:
                loop = asyncio.get_event_loop()
                node.result = await asyncio.wait_for(
                    loop.run_in_executor(None, node.func, context, dep_results),
                    timeout=node.timeout_sec,
                )
            node.status = "completed"

        except asyncio.TimeoutError:
            node.status = "timeout"
            node.error = f"Timed out after {node.timeout_sec}s"
            if not node.optional:
                logger.error("Required node %s timed out", node.name)
            else:
                logger.warning("Optional node %s timed out", node.name)

        except Exception as e:
            node.status = "failed"
            node.error = str(e)
            if not node.optional:
                logger.error("Required node %s failed: %s", node.name, e)
            else:
                logger.warning("Optional node %s failed: %s", node.name, e)

        node.elapsed_sec = time.time() - start

    def get_status(self) -> dict[str, dict[str, Any]]:
        return {
            name: {
                "status": node.status,
                "elapsed_sec": node.elapsed_sec,
                "error": node.error,
            }
            for name, node in self._nodes.items()
        }


def build_feature_extraction_dag() -> ExecutionDAG:
    """Build the standard feature extraction DAG.

    Video, audio, and text extraction run in parallel.
    Scene segmentation depends on video extraction.
    Text alignment depends on both text extraction and scene segmentation.
    """
    dag = ExecutionDAG()

    async def _video_extract(ctx, deps):
        return ctx.get("video_frames")

    async def _audio_extract(ctx, deps):
        return ctx.get("audio_features")

    async def _text_extract(ctx, deps):
        return ctx.get("text_data")

    async def _scene_segment(ctx, deps):
        return ctx.get("scenes")

    async def _text_align(ctx, deps):
        return ctx.get("aligned_text")

    async def _metadata_load(ctx, deps):
        return ctx.get("metadata")

    dag.add_node("video_extract", _video_extract)
    dag.add_node("audio_extract", _audio_extract)
    dag.add_node("text_extract", _text_extract)
    dag.add_node("metadata_load", _metadata_load)
    dag.add_node("scene_segment", _scene_segment, dependencies=["video_extract"])
    dag.add_node("text_align", _text_align, dependencies=["text_extract", "scene_segment"])

    return dag
