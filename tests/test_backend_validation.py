from __future__ import annotations

from backend.schemas import TrainingConfigSchema
from backend.services.config_service import validate_config


def test_validation_rejects_invalid_head_dimension_ratio() -> None:
    config = TrainingConfigSchema(hiddenDim=130, numHeads=8)
    result = validate_config(config)
    assert result.valid is False
    assert any(issue.field == "numHeads" for issue in result.issues)


def test_validation_warns_for_large_memory_budget() -> None:
    config = TrainingConfigSchema(batchSize=256, hiddenDim=256, depth=8)
    result = validate_config(config)
    assert any(issue.severity == "warning" for issue in result.issues)
