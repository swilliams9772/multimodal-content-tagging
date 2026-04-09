"""Retrieval-augmented prediction using similar scene labels as soft priors."""

from __future__ import annotations

import logging

import numpy as np

from src.retrieval.embedding_index import SceneEmbeddingIndex

logger = logging.getLogger(__name__)


class RetrievalAugmentedPredictor:
    """Augment model predictions with labels from similar scenes.

    Particularly useful for rare tags where the model may have limited
    training signal.
    """

    def __init__(
        self,
        index: SceneEmbeddingIndex,
        num_neighbors: int = 10,
        similarity_weight: float = 0.2,
        min_similarity: float = 0.5,
    ):
        self._index = index
        self._k = num_neighbors
        self._weight = similarity_weight
        self._min_sim = min_similarity

    def get_retrieval_priors(
        self,
        query_embeddings: np.ndarray,
        tag_names: list[str],
    ) -> np.ndarray:
        """Compute soft label priors from retrieved similar scenes.

        Args:
            query_embeddings: (B, D) scene embeddings
            tag_names: list of tag name strings

        Returns:
            (B, num_tags) soft prior probabilities from retrieval
        """
        results = self._index.search(query_embeddings, k=self._k)
        b = len(query_embeddings)
        n_tags = len(tag_names)

        priors = np.zeros((b, n_tags), dtype=np.float32)

        for q_idx, neighbors in enumerate(results):
            weights_sum = 0.0
            for entry, score in neighbors:
                if score < self._min_sim:
                    continue
                for t_idx, tag_name in enumerate(tag_names):
                    if tag_name in entry.labels:
                        priors[q_idx, t_idx] += score * entry.labels[tag_name]
                weights_sum += score

            if weights_sum > 0:
                priors[q_idx] /= weights_sum

        return priors

    def augment_predictions(
        self,
        model_probabilities: np.ndarray,
        query_embeddings: np.ndarray,
        tag_names: list[str],
    ) -> np.ndarray:
        """Blend model predictions with retrieval-based priors.

        Args:
            model_probabilities: (B, num_tags) model output
            query_embeddings: (B, D) scene embeddings
            tag_names: list of tag names

        Returns:
            (B, num_tags) augmented probabilities
        """
        priors = self.get_retrieval_priors(query_embeddings, tag_names)

        has_retrieval = priors.sum(axis=1) > 0
        augmented = model_probabilities.copy()
        for i in range(len(augmented)):
            if has_retrieval[i]:
                augmented[i] = (
                    (1 - self._weight) * model_probabilities[i]
                    + self._weight * priors[i]
                )

        return augmented
