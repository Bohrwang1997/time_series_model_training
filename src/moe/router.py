"""Routing utilities for mixture-of-experts layers."""

from __future__ import annotations

import torch
from torch import nn


class TopKRouter(nn.Module):
    """Route tokens to the top-k experts."""

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        top_k: int,
        jitter_noise: float = 0.0,
    ) -> None:
        super().__init__()
        if top_k > num_experts:
            raise ValueError("top_k cannot be greater than num_experts.")
        self.num_experts = num_experts
        self.top_k = top_k
        self.jitter_noise = jitter_noise
        self.projection = nn.Linear(d_model, num_experts)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.projection(inputs)
        if self.jitter_noise > 0:
            logits = logits + torch.randn_like(logits) * self.jitter_noise

        routing_probs = torch.softmax(logits, dim=-1)
        topk_weights, topk_indices = torch.topk(routing_probs, k=self.top_k, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        expert_load = routing_probs.mean(dim=(0, 1))
        expert_importance = torch.zeros_like(expert_load)
        for expert_idx in range(self.num_experts):
            expert_importance[expert_idx] = (topk_indices == expert_idx).float().mean()
        aux_loss = self.num_experts * torch.sum(expert_load * expert_importance)
        return topk_indices, topk_weights, aux_loss
