from __future__ import annotations

import torch

from advanced_modules import (
    AdaptiveFrequencyPositionalEncoding,
    AdvancedModuleConfig,
    MoeConfig,
    SwiGLUFeedForward,
)
from moe import MoEFeedForward, TopKRouter
from sequence_classifier import (
    BertStyleSequenceClassifier,
    ExtensibleModelConfig,
    ExtensibleTransformerClassifier,
)


def test_positional_encoding_preserves_shape() -> None:
    module = AdaptiveFrequencyPositionalEncoding(
        sequence_length=16,
        d_model=32,
        dropout=0.1,
        variant="dynamic_ntk",
    )
    inputs = torch.randn(2, 16, 32)
    outputs = module(inputs)
    assert outputs.shape == inputs.shape


def test_swiglu_feedforward_projects_back_to_model_dim() -> None:
    module = SwiGLUFeedForward(d_model=32, hidden_dim=64, dropout=0.1)
    inputs = torch.randn(2, 8, 32)
    outputs = module(inputs)
    assert outputs.shape == inputs.shape


def test_topk_router_returns_expected_shapes() -> None:
    router = TopKRouter(d_model=32, num_experts=4, top_k=2)
    inputs = torch.randn(2, 6, 32)
    indices, weights, aux_loss = router(inputs)
    assert indices.shape == (2, 6, 2)
    assert weights.shape == (2, 6, 2)
    assert aux_loss.ndim == 0


def test_moe_feedforward_returns_aux_loss() -> None:
    module = MoEFeedForward(
        d_model=32,
        hidden_dim=64,
        num_experts=4,
        top_k=2,
        dropout=0.1,
        shared_expert=True,
    )
    inputs = torch.randn(2, 8, 32)
    outputs, aux_loss = module(inputs)
    assert outputs.shape == inputs.shape
    assert aux_loss.item() >= 0


def test_extensible_transformer_classifier_forward() -> None:
    config = ExtensibleModelConfig(
        sequence_length=64,
        num_classes=4,
        patch_size=8,
        d_model=32,
        num_heads=4,
        num_layers=2,
        dim_feedforward=64,
        advanced=AdvancedModuleConfig(rope_variant="yarn", gated_mlp=True, ssm_hybrid=True),
        moe=MoeConfig(enabled=True, num_experts=4, top_k=2, shared_expert=True),
    )
    model = ExtensibleTransformerClassifier(config)
    logits, aux_loss = model(torch.randn(2, 64))
    assert logits.shape == (2, 4)
    assert aux_loss.item() >= 0


def test_bert_style_sequence_classifier_forward() -> None:
    config = ExtensibleModelConfig(
        sequence_length=64,
        num_classes=4,
        patch_size=8,
        d_model=32,
        num_heads=4,
        num_layers=2,
        dim_feedforward=64,
        model_family="bert",
        advanced=AdvancedModuleConfig(rope_variant="dynamic_ntk", gated_mlp=True),
    )
    model = BertStyleSequenceClassifier(config)
    logits, aux_loss = model(torch.randn(2, 64))
    assert logits.shape == (2, 4)
    assert aux_loss.item() >= 0
