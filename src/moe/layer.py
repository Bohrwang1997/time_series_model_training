"""Mixture-of-experts feed-forward layers."""

from __future__ import annotations

import torch
from torch import nn

from advanced_modules.feedforward import StandardFeedForward, SwiGLUFeedForward
from moe.router import TopKRouter


class MoEFeedForward(nn.Module):
    """Sparse top-k Mixture-of-Experts feed-forward block."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        num_experts: int,
        top_k: int,
        dropout: float,
        shared_expert: bool = False,
        use_gated_experts: bool = True,
    ) -> None:
        super().__init__()
        expert_cls = SwiGLUFeedForward if use_gated_experts else StandardFeedForward
        self.router = TopKRouter(d_model=d_model, num_experts=num_experts, top_k=top_k)
        self.experts = nn.ModuleList(
            [expert_cls(d_model=d_model, hidden_dim=hidden_dim, dropout=dropout) for _ in range(num_experts)]
        )
        self.shared_expert = (
            expert_cls(d_model=d_model, hidden_dim=hidden_dim, dropout=dropout)
            if shared_expert
            else None
        )

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        topk_indices, topk_weights, aux_loss = self.router(inputs)
        expert_outputs = []
        for expert in self.experts:
            expert_outputs.append(expert(inputs).unsqueeze(-2))
        stacked_outputs = torch.cat(expert_outputs, dim=-2)

        gather_index = topk_indices.unsqueeze(-1).expand(-1, -1, -1, stacked_outputs.size(-1))
        routed_outputs = torch.gather(stacked_outputs, dim=-2, index=gather_index)
        mixed = torch.sum(routed_outputs * topk_weights.unsqueeze(-1), dim=-2)

        if self.shared_expert is not None:
            mixed = mixed + self.shared_expert(inputs)

        return mixed, aux_loss
