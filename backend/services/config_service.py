"""Validation and persistence for workbench training configurations."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from backend.schemas import TrainingConfigSchema, ValidateConfigResponse, ValidationIssue
from backend.services.registry_service import load_model_template


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRESET_ROOT = PROJECT_ROOT / "configs" / "saved_presets"


def validate_config(config: TrainingConfigSchema) -> ValidateConfigResponse:
    """Validate configuration ranges and compatibility."""

    issues: list[ValidationIssue] = []
    compatibility_summary: list[str] = []

    if config.hiddenDim % config.numHeads != 0:
        issues.append(
            ValidationIssue(
                field="numHeads",
                severity="error",
                message="隐藏层维度必须能被注意力头数整除。",
            )
        )

    if config.modelFamily == "bert" and config.lora.enabled:
        compatibility_summary.append("当前 BERT 类数值模型支持 LoRA 配置展示，训练端建议先使用 Transformer 路径验证。")

    if config.moe.enabled and config.moe.topK > config.moe.numExperts:
        issues.append(
            ValidationIssue(
                field="moe.topK",
                severity="error",
                message="MoE 的 top-k 不能大于专家数量。",
            )
        )

    if config.batchSize * config.hiddenDim > 24576:
        issues.append(
            ValidationIssue(
                field="batchSize",
                severity="warning",
                message="当前 batch size 与 hidden dim 组合可能导致显存占用较高。",
            )
        )

    if config.advancedModules.linearAttention or config.advancedModules.sparseAttention:
        issues.append(
            ValidationIssue(
                field="advancedModules",
                severity="warning",
                message="线性注意力与稀疏注意力已预留开关，当前实现以前沿模块注册和实验对比为主。",
            )
        )

    template = load_model_template(config.modelName)
    compatibility_summary.append(f"已加载模板：{template['display_name']}")
    compatibility_summary.append(f"支持扩展：{', '.join(template['supported_extensions'])}")

    estimated_memory = round(
        config.batchSize * config.hiddenDim * max(1, config.depth) / 4096,
        2,
    )
    return ValidateConfigResponse(
        valid=not any(issue.severity == "error" for issue in issues),
        issues=issues,
        estimatedMemoryGb=estimated_memory,
        compatibilitySummary=compatibility_summary,
    )


def export_config(config: TrainingConfigSchema, output_name: str | None = None) -> Path:
    """Persist configuration to local JSON."""

    PRESET_ROOT.mkdir(parents=True, exist_ok=True)
    file_name = output_name or f"{config.experimentName}-{uuid4().hex[:8]}.json"
    output_path = PRESET_ROOT / file_name
    output_path.write_text(
        json.dumps(config.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return output_path


def import_config(file_bytes: bytes) -> TrainingConfigSchema:
    """Load configuration from JSON bytes."""

    payload = json.loads(file_bytes.decode("utf-8"))
    return TrainingConfigSchema(**payload)
