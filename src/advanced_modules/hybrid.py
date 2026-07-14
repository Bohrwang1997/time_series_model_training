"""Hybrid sequence mixing blocks inspired by 2023-2025 long sequence models."""

from __future__ import annotations

import torch
from torch import nn


class HybridSequenceMixer(nn.Module):
    """Depthwise convolutional mixer used as a lightweight SSM-style hybrid block."""

    def __init__(self, d_model: int, kernel_size: int = 5, dropout: float = 0.1) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.norm = nn.LayerNorm(d_model)
        self.depthwise_conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=kernel_size,
            padding=padding,
            groups=d_model,
        )
        self.pointwise = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.gate = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = inputs
        hidden = self.norm(inputs).transpose(1, 2)
        mixed = self.pointwise(self.depthwise_conv(hidden)).transpose(1, 2)
        gated = torch.sigmoid(self.gate(inputs)) * mixed
        return residual + self.dropout(gated)
