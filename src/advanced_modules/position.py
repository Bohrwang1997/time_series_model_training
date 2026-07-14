"""Position encodings inspired by long-context Transformer improvements."""

from __future__ import annotations

import math

import torch
from torch import nn


def _build_base_encoding(sequence_length: int, d_model: int) -> torch.Tensor:
    position = torch.arange(sequence_length, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * (-math.log(10000.0) / d_model)
    )
    encoding = torch.zeros(sequence_length, d_model, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(position * div_term)
    encoding[:, 1::2] = torch.cos(position * div_term)
    return encoding


class AdaptiveFrequencyPositionalEncoding(nn.Module):
    """Learnable positional encoding with RoPE-inspired scaling variants."""

    def __init__(
        self,
        sequence_length: int,
        d_model: int,
        dropout: float,
        variant: str = "none",
    ) -> None:
        super().__init__()
        if variant not in {"none", "dynamic_ntk", "yarn"}:
            raise ValueError(f"Unsupported positional variant: {variant}")

        base = _build_base_encoding(sequence_length, d_model)
        if variant == "dynamic_ntk":
            scale = torch.linspace(1.0, 1.35, steps=sequence_length).unsqueeze(1)
            base = base * scale
        if variant == "yarn":
            ramp = torch.linspace(0.85, 1.4, steps=sequence_length).unsqueeze(1)
            base = base * ramp

        self.variant = variant
        self.position_embeddings = nn.Parameter(base.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        positions = self.position_embeddings[:, : inputs.size(1), :]
        return self.dropout(inputs + positions)
