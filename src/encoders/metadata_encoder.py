"""Structured metadata encoder for genre, maturity, talent, and other fields."""

from __future__ import annotations

import torch
import torch.nn as nn


class MetadataEncoder(nn.Module):
    """Encode structured editorial metadata into a dense embedding.

    Embeds categorical fields (genre, maturity rating) via learned embeddings
    and combines with numerical features through an MLP projection.
    """

    def __init__(
        self,
        genre_vocab_size: int = 50,
        rating_vocab_size: int = 10,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        projection_dim: int = 768,
        num_numerical_features: int = 2,
    ):
        super().__init__()
        self.projection_dim = projection_dim

        self.genre_embedding = nn.EmbeddingBag(genre_vocab_size, embedding_dim, mode="mean")
        self.rating_embedding = nn.Embedding(rating_vocab_size, embedding_dim)

        input_dim = embedding_dim * 2 + num_numerical_features

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, projection_dim),
        )

        self._genre_vocab: dict[str, int] = {}
        self._rating_vocab: dict[str, int] = {}

    def build_vocab(
        self,
        genre_labels: list[str],
        rating_labels: list[str],
    ) -> None:
        """Build vocabulary mappings from label lists."""
        self._genre_vocab = {g: i for i, g in enumerate(sorted(set(genre_labels)))}
        self._rating_vocab = {r: i for i, r in enumerate(sorted(set(rating_labels)))}

    def encode_genres(self, genres: list[list[str]], device: torch.device) -> torch.Tensor:
        """Convert genre string lists to embedding bag inputs."""
        indices = []
        offsets = [0]
        for genre_list in genres:
            for g in genre_list:
                idx = self._genre_vocab.get(g.lower(), 0)
                indices.append(idx)
            offsets.append(len(indices))

        indices_t = torch.tensor(indices, dtype=torch.long, device=device)
        offsets_t = torch.tensor(offsets[:-1], dtype=torch.long, device=device)
        return self.genre_embedding(indices_t, offsets_t)

    def encode_ratings(self, ratings: list[str], device: torch.device) -> torch.Tensor:
        """Convert rating strings to embedding indices."""
        indices = [self._rating_vocab.get(r, 0) for r in ratings]
        return self.rating_embedding(torch.tensor(indices, dtype=torch.long, device=device))

    def forward(
        self,
        genre_embed: torch.Tensor,
        rating_embed: torch.Tensor,
        numerical_features: torch.Tensor,
        metadata_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode metadata features.

        Args:
            genre_embed: (B, embedding_dim) genre embeddings
            rating_embed: (B, embedding_dim) rating embeddings
            numerical_features: (B, num_numerical) e.g. [release_year_norm, runtime_norm]
            metadata_mask: (B,) boolean — True if metadata is present

        Returns:
            (B, projection_dim) metadata embedding
        """
        combined = torch.cat([genre_embed, rating_embed, numerical_features], dim=-1)
        embedding = self.mlp(combined)

        if metadata_mask is not None:
            embedding = embedding * metadata_mask.unsqueeze(-1).float()

        return embedding

    def encode_from_raw(
        self,
        genres: list[list[str]],
        ratings: list[str],
        release_years: list[float],
        runtimes: list[float],
    ) -> torch.Tensor:
        """Convenience: encode from raw metadata fields."""
        device = next(self.parameters()).device

        genre_embed = self.encode_genres(genres, device)
        rating_embed = self.encode_ratings(ratings, device)

        year_t = torch.tensor(release_years, dtype=torch.float32, device=device).unsqueeze(-1)
        runtime_t = torch.tensor(runtimes, dtype=torch.float32, device=device).unsqueeze(-1)

        year_norm = (year_t - 2000) / 30.0
        runtime_norm = runtime_t / 180.0

        numerical = torch.cat([year_norm, runtime_norm], dim=-1)
        return self.forward(genre_embed, rating_embed, numerical)
