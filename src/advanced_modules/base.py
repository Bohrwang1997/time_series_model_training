"""Base abstractions for pluggable advanced sequence modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import torch
from torch import nn


@dataclass
class AdvancedModuleConfig:
    """Configuration for optional advanced modules."""

    rope_variant: str = "none"
    gated_mlp: bool = False
    ssm_hybrid: bool = False
    sparse_attention: bool = False
    linear_attention: bool = False
    extra_options: dict[str, float | int | bool | str] = field(default_factory=dict)


@dataclass
class MoeConfig:
    """Configuration for MoE feed-forward blocks."""

    enabled: bool = False
    num_experts: int = 4
    top_k: int = 2
    capacity_factor: float = 1.25
    router_type: str = "topk"
    load_balance_loss_weight: float = 0.01
    shared_expert: bool = False


class SequenceModule(Protocol):
    """Protocol for modules that transform sequence tokens."""

    def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
        ...


class ResidualSequenceModule(nn.Module):
    """Base class for residual sequence modules."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
