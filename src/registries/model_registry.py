"""Registry for supported model families and templates."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelTemplate:
    """Metadata describing a selectable model template."""

    name: str
    family: str
    display_name: str
    size_label: str
    scenario: str
    description: str
    defaults: dict
    supported_extensions: list[str]


MODEL_TEMPLATES = [
    ModelTemplate(
        name="numeric-transformer-base",
        family="transformer",
        display_name="Numeric Transformer Base",
        size_label="30M",
        scenario="固定长度数值序列分类",
        description="基于 Patch Embedding 的基础 Transformer，适合当前 4096 长度数值序列任务。",
        defaults={
            "patchSize": 16,
            "hiddenDim": 128,
            "numHeads": 4,
            "depth": 4,
            "learningRate": 0.001,
            "weightDecay": 0.0001,
            "dropout": 0.1,
        },
        supported_extensions=["dynamic_ntk", "yarn", "swiglu", "ssm_hybrid"],
    ),
    ModelTemplate(
        name="numeric-transformer-moe",
        family="transformer",
        display_name="Numeric Transformer MoE",
        size_label="42M",
        scenario="多结构实验与专家路由研究",
        description="在基础 Transformer 上启用 MoE FFN 和前沿结构插件，适合实验对比。",
        defaults={
            "patchSize": 16,
            "hiddenDim": 192,
            "numHeads": 6,
            "depth": 4,
            "learningRate": 0.0005,
            "weightDecay": 0.0001,
            "dropout": 0.1,
        },
        supported_extensions=["dynamic_ntk", "yarn", "swiglu", "ssm_hybrid", "moe"],
    ),
    ModelTemplate(
        name="sequence-bert-lite",
        family="bert",
        display_name="Sequence BERT Lite",
        size_label="36M",
        scenario="数值序列 BERT 类结构适配实验",
        description="移除文本 token 处理逻辑，保留 CLS 池化思路的 BERT 类数值序列编码器。",
        defaults={
            "patchSize": 16,
            "hiddenDim": 128,
            "numHeads": 4,
            "depth": 6,
            "learningRate": 0.0003,
            "weightDecay": 0.0001,
            "dropout": 0.1,
        },
        supported_extensions=["dynamic_ntk", "swiglu", "ssm_hybrid", "moe"],
    ),
]


def list_model_templates() -> list[dict]:
    """Return all model templates as dictionaries."""

    return [asdict(template) for template in MODEL_TEMPLATES]


def get_model_template(name: str) -> dict:
    """Get one model template by name."""

    for template in MODEL_TEMPLATES:
        if template.name == name:
            return asdict(template)
    raise KeyError(f"Unknown model template: {name}")
