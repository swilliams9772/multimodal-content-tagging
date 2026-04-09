"""Vector index for scene embeddings — powers retrieval-augmented prediction."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class IndexEntry:
    scene_id: str
    title_id: str
    labels: dict[str, float] = field(default_factory=dict)


class SceneEmbeddingIndex:
    """FAISS-based vector index for scene embeddings.

    Supports building, searching, saving, and loading the index.
    Falls back to brute-force numpy search if FAISS is unavailable.
    """

    def __init__(self, embedding_dim: int = 768, index_type: str = "flat"):
        self._dim = embedding_dim
        self._index_type = index_type
        self._index = None
        self._entries: list[IndexEntry] = []
        self._use_faiss = False

        try:
            import faiss
            self._use_faiss = True
            if index_type == "flat":
                self._index = faiss.IndexFlatIP(embedding_dim)
            elif index_type == "ivfpq":
                quantizer = faiss.IndexFlatIP(embedding_dim)
                self._index = faiss.IndexIVFPQ(quantizer, embedding_dim, 100, 16, 8)
            else:
                self._index = faiss.IndexFlatIP(embedding_dim)
        except ImportError:
            logger.warning("FAISS not installed; using brute-force numpy search")
            self._embeddings_store: list[np.ndarray] = []

    @property
    def size(self) -> int:
        return len(self._entries)

    def add(
        self,
        embeddings: np.ndarray,
        entries: list[IndexEntry],
    ) -> None:
        """Add scene embeddings to the index.

        Args:
            embeddings: (N, D) float32 normalized embeddings
            entries: metadata for each embedding
        """
        assert len(embeddings) == len(entries)
        embeddings = embeddings.astype(np.float32)

        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.maximum(norms, 1e-8)

        if self._use_faiss:
            if hasattr(self._index, "is_trained") and not self._index.is_trained:
                self._index.train(embeddings)
            self._index.add(embeddings)
        else:
            self._embeddings_store.append(embeddings)

        self._entries.extend(entries)

    def search(
        self,
        query_embeddings: np.ndarray,
        k: int = 10,
    ) -> list[list[tuple[IndexEntry, float]]]:
        """Find k-nearest scenes for each query.

        Args:
            query_embeddings: (Q, D) query embeddings

        Returns:
            For each query, a list of (entry, score) tuples sorted by similarity.
        """
        query_embeddings = query_embeddings.astype(np.float32)
        norms = np.linalg.norm(query_embeddings, axis=1, keepdims=True)
        query_embeddings = query_embeddings / np.maximum(norms, 1e-8)

        if self._use_faiss:
            scores, indices = self._index.search(query_embeddings, k)
        else:
            all_emb = np.concatenate(self._embeddings_store, axis=0)
            sim = query_embeddings @ all_emb.T
            indices = np.argsort(-sim, axis=1)[:, :k]
            scores = np.take_along_axis(sim, indices, axis=1)

        results = []
        for q in range(len(query_embeddings)):
            q_results = []
            for i in range(k):
                idx = int(indices[q, i])
                if 0 <= idx < len(self._entries):
                    q_results.append((self._entries[idx], float(scores[q, i])))
            results.append(q_results)

        return results

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        if self._use_faiss:
            import faiss
            faiss.write_index(self._index, str(directory / "scene_index.faiss"))
        else:
            all_emb = np.concatenate(self._embeddings_store, axis=0)
            np.save(directory / "scene_embeddings.npy", all_emb)

        metadata = [
            {"scene_id": e.scene_id, "title_id": e.title_id, "labels": e.labels}
            for e in self._entries
        ]
        (directory / "scene_metadata.json").write_text(json.dumps(metadata))

    def load(self, directory: str | Path) -> None:
        directory = Path(directory)

        if self._use_faiss:
            import faiss
            self._index = faiss.read_index(str(directory / "scene_index.faiss"))
        else:
            emb = np.load(directory / "scene_embeddings.npy")
            self._embeddings_store = [emb]

        metadata = json.loads((directory / "scene_metadata.json").read_text())
        self._entries = [
            IndexEntry(
                scene_id=m["scene_id"],
                title_id=m["title_id"],
                labels=m.get("labels", {}),
            )
            for m in metadata
        ]
