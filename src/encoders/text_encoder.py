"""Multilingual text encoder for subtitles, ASR transcripts, and OCR text."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class TextEncoder(nn.Module):
    """Encode text input (subtitles, ASR, OCR) into scene-level embeddings.

    Uses a pretrained multilingual transformer (e.g., XLM-RoBERTa) with an
    optional trainable projection head.
    """

    def __init__(
        self,
        backbone_name: str = "xlm-roberta-base",
        pretrained: bool = True,
        frozen: bool = False,
        projection_dim: int = 768,
        max_tokens: int = 512,
        pool_strategy: str = "cls",
    ):
        super().__init__()
        self.projection_dim = projection_dim
        self.max_tokens = max_tokens
        self.pool_strategy = pool_strategy
        self._tokenizer = None

        self.backbone, backbone_dim = self._build_backbone(backbone_name, pretrained)

        if frozen:
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.projection = nn.Sequential(
            nn.Linear(backbone_dim, projection_dim),
            nn.GELU(),
            nn.LayerNorm(projection_dim),
            nn.Linear(projection_dim, projection_dim),
        )

    def _build_backbone(
        self, name: str, pretrained: bool
    ) -> tuple[nn.Module, int]:
        try:
            from transformers import AutoModel, AutoTokenizer
            model = AutoModel.from_pretrained(name) if pretrained else AutoModel.from_config(
                __import__("transformers").AutoConfig.from_pretrained(name)
            )
            self._tokenizer = AutoTokenizer.from_pretrained(name)
            dim = model.config.hidden_size
            return model, dim
        except Exception:
            logger.warning("Could not load %s; using text encoder stub", name)
            return _TextEncoderStub(), 768

    @property
    def tokenizer(self):
        return self._tokenizer

    def tokenize(self, texts: list[str]) -> dict[str, torch.Tensor]:
        """Tokenize a batch of texts for model input."""
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer not available (backbone failed to load)")
        return self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_tokens,
            return_tensors="pt",
        )

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        texts: list[str] | None = None,
    ) -> torch.Tensor:
        """Encode text to scene-level embeddings.

        Either pass tokenized inputs (input_ids + attention_mask) or raw texts.

        Args:
            input_ids: (B, L) token IDs
            attention_mask: (B, L) attention mask
            text_mask: (B,) boolean — True if text is present for this scene
            texts: list of raw text strings (alternative to input_ids)

        Returns:
            (B, projection_dim) text embeddings
        """
        if texts is not None:
            tokens = self.tokenize(texts)
            input_ids = tokens["input_ids"].to(next(self.parameters()).device)
            attention_mask = tokens["attention_mask"].to(next(self.parameters()).device)

        if input_ids is None:
            raise ValueError("Either input_ids or texts must be provided")

        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)

        if hasattr(outputs, "last_hidden_state"):
            hidden = outputs.last_hidden_state
        else:
            hidden = outputs

        if self.pool_strategy == "cls":
            pooled = hidden[:, 0]
        elif self.pool_strategy == "mean":
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            else:
                pooled = hidden.mean(dim=1)
        else:
            pooled = hidden[:, 0]

        embedding = self.projection(pooled)

        if text_mask is not None:
            embedding = embedding * text_mask.unsqueeze(-1).float()

        return embedding


class _TextEncoderStub(nn.Module):
    """Fallback text encoder when transformers library is unavailable."""

    def __init__(self, vocab_size: int = 50000, embed_dim: int = 768):
        super().__init__()
        self.embeddings = nn.Embedding(vocab_size, embed_dim)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.config = type("Config", (), {"hidden_size": embed_dim})()

    def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        x = self.embeddings(input_ids)
        return x
