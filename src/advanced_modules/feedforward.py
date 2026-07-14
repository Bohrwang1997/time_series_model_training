"""Feed-forward modules inspired by recent Transformer variants."""

from __future__ import annotations

import torch
from torch import nn


class StandardFeedForward(nn.Module):
    """Default Transformer feed-forward block."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


class SwiGLUFeedForward(nn.Module):
    """SwiGLU feed-forward block inspired by PaLM/LLaMA family models."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.gate_projection = nn.Linear(d_model, hidden_dim)
        self.value_projection = nn.Linear(d_model, hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        gate = torch.nn.functional.silu(self.gate_projection(inputs))
        value = self.value_projection(inputs)
        mixed = gate * value
        mixed = self.dropout(mixed)
        return self.dropout(self.output_projection(mixed))
