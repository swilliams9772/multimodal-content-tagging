"""Cross-attention, self-attention, and modality-gating layers."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttention(nn.Module):
    """Multi-head cross-attention: query from one modality, key/value from another."""

    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert embed_dim % num_heads == 0

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            query: (B, Nq, D) — queries from one modality
            key_value: (B, Nkv, D) — keys/values from another modality
            mask: (B, Nkv) boolean — True for valid positions

        Returns:
            (B, Nq, D) attended output
        """
        query = self.norm_q(query)
        key_value = self.norm_kv(key_value)

        b, nq, d = query.shape
        nkv = key_value.size(1)

        q = self.q_proj(query).reshape(b, nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key_value).reshape(b, nkv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(key_value).reshape(b, nkv, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            attn_mask = mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, Nkv)
            attn = attn.masked_fill(~attn_mask, float("-inf"))

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(b, nq, d)
        return self.out_proj(out)


class ModalityGate(nn.Module):
    """Learned gating mechanism to weight modality contributions.

    Handles missing modalities by zeroing out their gate values.
    """

    def __init__(self, embed_dim: int, num_modalities: int = 4):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(embed_dim * num_modalities, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, num_modalities),
        )
        self.num_modalities = num_modalities

    def forward(
        self,
        modality_embeddings: list[torch.Tensor],
        modality_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute gated combination of modality embeddings.

        Args:
            modality_embeddings: list of (B, D) tensors, one per modality
            modality_mask: (B, num_modalities) boolean — True if modality present

        Returns:
            (B, D) gated fused embedding
        """
        stacked = torch.stack(modality_embeddings, dim=1)  # (B, M, D)
        concat = torch.cat(modality_embeddings, dim=-1)  # (B, M*D)

        gates = self.gate_net(concat)  # (B, M)

        if modality_mask is not None:
            gates = gates.masked_fill(~modality_mask, float("-inf"))

        gates = F.softmax(gates, dim=-1).unsqueeze(-1)  # (B, M, 1)
        fused = (stacked * gates).sum(dim=1)  # (B, D)
        return fused


class FeedForward(nn.Module):
    """Position-wise feed-forward with GELU activation."""

    def __init__(self, embed_dim: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class FusionTransformerLayer(nn.Module):
    """Single layer of the cross-modal fusion transformer.

    Applies self-attention over all modality tokens, then feed-forward.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        ffn_dim: int = 3072,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True,
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = FeedForward(embed_dim, ffn_dim, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        x, _ = self.self_attn(x, x, x, key_padding_mask=mask)
        x = self.dropout(x) + residual
        x = self.ffn(x)
        return x
