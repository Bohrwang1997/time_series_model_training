"""Registry for advanced extension modules and compatibility metadata."""

from __future__ import annotations


EXTENSION_REGISTRY = [
    {
        "name": "dynamic_ntk",
        "type": "position",
        "title": "Dynamic NTK Position Scaling",
        "years": "2023-2025",
        "description": "RoPE 风格的长上下文频率缩放，适合更长序列的稳定位置建模。",
        "compatibleFamilies": ["transformer", "bert"],
    },
    {
        "name": "yarn",
        "type": "position",
        "title": "YaRN-style Position Scaling",
        "years": "2023-2025",
        "description": "采用分段放缩思路增强高频与低频位置特征，适合作为位置编码增强选项。",
        "compatibleFamilies": ["transformer", "bert"],
    },
    {
        "name": "swiglu",
        "type": "feedforward",
        "title": "SwiGLU FeedForward",
        "years": "2023-2025",
        "description": "以门控前馈替换标准 FFN，增强非线性表达能力与参数利用效率。",
        "compatibleFamilies": ["transformer", "bert"],
    },
    {
        "name": "ssm_hybrid",
        "type": "hybrid",
        "title": "Hybrid Sequence Mixer",
        "years": "2023-2025",
        "description": "在注意力前注入轻量时序混合块，模拟状态空间模型与卷积混合结构。",
        "compatibleFamilies": ["transformer", "bert"],
    },
    {
        "name": "moe",
        "type": "expert",
        "title": "Sparse Mixture of Experts",
        "years": "2023-2025",
        "description": "以 top-k 路由的专家前馈替换标准 FFN，并支持共享专家与负载均衡损失。",
        "compatibleFamilies": ["transformer", "bert"],
    },
]


def list_extensions() -> list[dict]:
    """Return all extension metadata."""

    return EXTENSION_REGISTRY
