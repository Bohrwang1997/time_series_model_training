"""FastAPI backend for the fine-tuning workbench."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import TrainingConfigSchema
from backend.services.config_service import export_config, import_config, validate_config
from backend.services.registry_service import load_extensions, load_model_catalog, load_model_template
from backend.services.training_service import (
    get_latest_available_results,
    get_task_results,
    get_task_status,
    start_training,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="Fine-tuning Workbench API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/models")
def list_models() -> list[dict]:
    return load_model_catalog()


@app.get("/api/models/{model_name}/template")
def get_model_template_api(model_name: str) -> dict:
    return load_model_template(model_name)


@app.get("/api/advanced-modules")
def get_advanced_modules() -> list[dict]:
    return load_extensions()


@app.post("/api/config/validate")
def validate_config_api(config: TrainingConfigSchema) -> dict:
    return validate_config(config).model_dump()


@app.post("/api/config/export")
def export_config_api(config: TrainingConfigSchema) -> dict:
    file_path = export_config(config)
    return {"filePath": str(file_path)}


@app.post("/api/config/import")
async def import_config_api(file: UploadFile = File(...)) -> dict:
    config = import_config(await file.read())
    return config.model_dump()


@app.post("/api/train/start")
def start_training_api(config: TrainingConfigSchema) -> dict:
    return start_training(config).model_dump()


@app.get("/api/train/{task_id}/status")
def get_training_status_api(task_id: str) -> dict:
    return get_task_status(task_id).model_dump()


@app.get("/api/results/{task_id}")
def get_results_api(task_id: str) -> dict:
    return get_task_results(task_id)


@app.get("/api/results/latest")
def get_latest_results_api() -> dict:
    return get_latest_available_results()
