"""Pydantic schemas for the workbench backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class LoraConfigSchema(BaseModel):
    enabled: bool = True
    r: int = Field(default=8, ge=1, le=128)
    alpha: int = Field(default=16, ge=1, le=256)
    dropout: float = Field(default=0.1, ge=0.0, le=0.9)
    targetModules: list[str] = Field(default_factory=lambda: ["query", "value"])


class MoeConfigSchema(BaseModel):
    enabled: bool = False
    numExperts: int = Field(default=4, ge=1, le=32)
    topK: int = Field(default=2, ge=1, le=8)
    capacityFactor: float = Field(default=1.25, ge=1.0, le=4.0)
    routerType: Literal["topk", "switch", "shared"] = "topk"
    loadBalanceLossWeight: float = Field(default=0.01, ge=0.0, le=1.0)
    sharedExpert: bool = False


class AdvancedModuleConfigSchema(BaseModel):
    ropeVariant: Literal["none", "dynamic_ntk", "yarn"] = "none"
    gatedMlp: bool = False
    linearAttention: bool = False
    ssmHybrid: bool = False
    sparseAttention: bool = False


class TrainingConfigSchema(BaseModel):
    experimentName: str = "demo-experiment"
    datasetPath: str = "./train.zip"
    modelFamily: Literal["transformer", "bert"] = "transformer"
    modelName: str = "numeric-transformer-base"
    learningRate: float = Field(default=0.001, gt=0.0, le=1.0)
    weightDecay: float = Field(default=0.0001, ge=0.0, le=1.0)
    dropout: float = Field(default=0.1, ge=0.0, le=0.9)
    epochs: int = Field(default=20, ge=1, le=500)
    batchSize: int = Field(default=32, ge=1, le=1024)
    gradientAccumulationSteps: int = Field(default=1, ge=1, le=128)
    optimizer: Literal["adamw", "adam", "lion", "sgd"] = "adamw"
    scheduler: Literal["linear", "cosine", "none"] = "cosine"
    earlyStoppingPatience: int = Field(default=8, ge=1, le=50)
    randomSeed: int = Field(default=42, ge=0, le=100000)
    patchSize: int = Field(default=16, ge=1, le=1024)
    hiddenDim: int = Field(default=128, ge=16, le=2048)
    numHeads: int = Field(default=4, ge=1, le=32)
    depth: int = Field(default=4, ge=1, le=48)
    ffnMultiplier: int = Field(default=4, ge=1, le=16)
    numWorkers: int = Field(default=0, ge=0, le=32)
    lora: LoraConfigSchema = Field(default_factory=LoraConfigSchema)
    moe: MoeConfigSchema = Field(default_factory=MoeConfigSchema)
    advancedModules: AdvancedModuleConfigSchema = Field(default_factory=AdvancedModuleConfigSchema)


class ValidationIssue(BaseModel):
    field: str
    severity: Literal["error", "warning"]
    message: str


class ValidateConfigResponse(BaseModel):
    valid: bool
    issues: list[ValidationIssue]
    estimatedMemoryGb: float | None = None
    compatibilitySummary: list[str] = Field(default_factory=list)


class TrainStartResponse(BaseModel):
    taskId: str
    accepted: bool
    outputDir: str


class TaskStatusResponse(BaseModel):
    taskId: str
    status: Literal["queued", "running", "completed", "failed"]
    outputDir: str
    summary: dict | None = None
    error: str | None = None
