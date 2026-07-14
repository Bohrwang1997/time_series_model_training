"""Transformer models for numeric sequence classification."""

from __future__ import annotations

import math

import torch
from torch import nn


def build_sinusoidal_position_encoding(sequence_length: int, d_model: int) -> torch.Tensor:
    """Create sinusoidal embeddings as the initialization of learnable positions."""

    position = torch.arange(sequence_length, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * (-math.log(10000.0) / d_model)
    )
    encoding = torch.zeros(sequence_length, d_model, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(position * div_term)
    encoding[:, 1::2] = torch.cos(position * div_term)
    return encoding


class LearnableSinusoidalPositionalEncoding(nn.Module):
    """Sinusoidal positional encoding with trainable parameters."""

    def __init__(self, sequence_length: int, d_model: int, dropout: float) -> None:
        super().__init__()
        initial_encoding = build_sinusoidal_position_encoding(sequence_length, d_model)
        self.position_embeddings = nn.Parameter(initial_encoding.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        position_embeddings = self.position_embeddings[:, : inputs.size(1), :]
        return self.dropout(inputs + position_embeddings)


class NumericPatchEmbedding(nn.Module):
    """Convert a 1D numeric sequence into Transformer tokens."""

    def __init__(
        self,
        sequence_length: int,
        patch_size: int,
        d_model: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if sequence_length % patch_size != 0:
            raise ValueError("Sequence length must be divisible by patch size.")

        self.sequence_length = sequence_length
        self.patch_size = patch_size
        self.num_patches = sequence_length // patch_size
        self.input_norm = nn.LayerNorm(patch_size)
        self.projection = nn.Linear(patch_size, d_model)
        self.output_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch_size = inputs.size(0)
        patches = inputs.view(batch_size, self.num_patches, self.patch_size)
        patches = self.input_norm(patches)
        embeddings = self.projection(patches)
        embeddings = self.output_norm(embeddings)
        return self.dropout(embeddings)


class TransformerClassifier(nn.Module):
    """Transformer encoder for continuous numeric sequence classification."""

    def __init__(
        self,
        sequence_length: int = 4096,
        num_classes: int = 4,
        patch_size: int = 16,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads.")

        self.embedding = NumericPatchEmbedding(
            sequence_length=sequence_length,
            patch_size=patch_size,
            d_model=d_model,
            dropout=dropout,
        )
        self.position_encoding = LearnableSinusoidalPositionalEncoding(
            sequence_length=sequence_length // patch_size,
            d_model=d_model,
            dropout=dropout,
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )
        self.pool_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        tokens = self.embedding(inputs)
        tokens = self.position_encoding(tokens)
        encoded = self.encoder(tokens)
        pooled = encoded.mean(dim=1)
        pooled = self.pool_norm(pooled)
        return self.classifier(pooled)
