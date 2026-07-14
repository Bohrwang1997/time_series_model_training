"""Extensible Transformer and BERT-like classifiers for numeric sequences."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

from advanced_modules import (
    AdaptiveFrequencyPositionalEncoding,
    AdvancedModuleConfig,
    HybridSequenceMixer,
    MoeConfig,
    StandardFeedForward,
    SwiGLUFeedForward,
)
from moe import MoEFeedForward
from sequence_classifier.model import NumericPatchEmbedding


@dataclass
class ExtensibleModelConfig:
    """Configuration for extensible sequence classifiers."""

    sequence_length: int = 4096
    num_classes: int = 4
    patch_size: int = 16
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 4
    dim_feedforward: int = 512
    dropout: float = 0.1
    model_family: str = "transformer"
    advanced: AdvancedModuleConfig = field(default_factory=AdvancedModuleConfig)
    moe: MoeConfig = field(default_factory=MoeConfig)


class ExtensibleEncoderBlock(nn.Module):
    """Encoder block with optional hybrid mixing and MoE feed-forward."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float,
        advanced: AdvancedModuleConfig,
        moe: MoeConfig,
    ) -> None:
        super().__init__()
        self.hybrid = HybridSequenceMixer(d_model=d_model, dropout=dropout) if advanced.ssm_hybrid else None
        self.attention_norm = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.feedforward_norm = nn.LayerNorm(d_model)
        if moe.enabled:
            self.feedforward = MoEFeedForward(
                d_model=d_model,
                hidden_dim=dim_feedforward,
                num_experts=moe.num_experts,
                top_k=moe.top_k,
                dropout=dropout,
                shared_expert=moe.shared_expert,
                use_gated_experts=advanced.gated_mlp,
            )
        elif advanced.gated_mlp:
            self.feedforward = SwiGLUFeedForward(
                d_model=d_model,
                hidden_dim=dim_feedforward,
                dropout=dropout,
            )
        else:
            self.feedforward = StandardFeedForward(
                d_model=d_model,
                hidden_dim=dim_feedforward,
                dropout=dropout,
            )
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        aux_loss = torch.zeros((), device=inputs.device, dtype=inputs.dtype)
        hidden = self.hybrid(inputs) if self.hybrid is not None else inputs

        normed = self.attention_norm(hidden)
        attention_output, _ = self.attention(normed, normed, normed, need_weights=False)
        hidden = hidden + self.attention_dropout(attention_output)

        normed = self.feedforward_norm(hidden)
        if isinstance(self.feedforward, MoEFeedForward):
            ff_output, aux_loss = self.feedforward(normed)
        else:
            ff_output = self.feedforward(normed)
        hidden = hidden + self.output_dropout(ff_output)
        return hidden, aux_loss


class ExtensibleTransformerClassifier(nn.Module):
    """Transformer classifier with pluggable advanced modules."""

    def __init__(self, config: ExtensibleModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = NumericPatchEmbedding(
            sequence_length=config.sequence_length,
            patch_size=config.patch_size,
            d_model=config.d_model,
            dropout=config.dropout,
        )
        self.position_encoding = AdaptiveFrequencyPositionalEncoding(
            sequence_length=config.sequence_length // config.patch_size,
            d_model=config.d_model,
            dropout=config.dropout,
            variant=config.advanced.rope_variant,
        )
        self.blocks = nn.ModuleList(
            [
                ExtensibleEncoderBlock(
                    d_model=config.d_model,
                    num_heads=config.num_heads,
                    dim_feedforward=config.dim_feedforward,
                    dropout=config.dropout,
                    advanced=config.advanced,
                    moe=config.moe,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Sequential(
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, config.num_classes),
        )

    def encode(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.position_encoding(self.embedding(inputs))
        aux_losses = []
        for block in self.blocks:
            hidden, aux_loss = block(hidden)
            aux_losses.append(aux_loss)
        total_aux = torch.stack(aux_losses).sum() if aux_losses else torch.zeros((), device=inputs.device)
        return self.norm(hidden), total_aux

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden, aux_loss = self.encode(inputs)
        pooled = hidden.mean(dim=1)
        return self.head(pooled), aux_loss


class BertStyleSequenceClassifier(ExtensibleTransformerClassifier):
    """BERT-like classifier adapted for continuous numeric sequences."""

    def __init__(self, config: ExtensibleModelConfig) -> None:
        super().__init__(config)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.d_model))
        self.position_encoding = AdaptiveFrequencyPositionalEncoding(
            sequence_length=(config.sequence_length // config.patch_size) + 1,
            d_model=config.d_model,
            dropout=config.dropout,
            variant=config.advanced.rope_variant,
        )

    def encode(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.embedding(inputs)
        cls_token = self.cls_token.expand(hidden.size(0), -1, -1)
        hidden = torch.cat([cls_token, hidden], dim=1)
        hidden = self.position_encoding(hidden)
        aux_losses = []
        for block in self.blocks:
            hidden, aux_loss = block(hidden)
            aux_losses.append(aux_loss)
        total_aux = torch.stack(aux_losses).sum() if aux_losses else torch.zeros((), device=inputs.device)
        return self.norm(hidden), total_aux

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden, aux_loss = self.encode(inputs)
        cls_hidden = hidden[:, 0, :]
        return self.head(cls_hidden), aux_loss
