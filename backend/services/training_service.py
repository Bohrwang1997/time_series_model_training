"""Launch and monitor training jobs from the visual workbench."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import subprocess
import sys
from uuid import uuid4

from backend.schemas import TaskStatusResponse, TrainingConfigSchema, TrainStartResponse


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
TRAIN_SCRIPT = PROJECT_ROOT / "train_workbench.py"


@dataclass
class TaskState:
    """In-memory task state."""

    task_id: str
    process: subprocess.Popen[str]
    output_dir: Path
    config_path: Path


TASKS: dict[str, TaskState] = {}


def _build_command(config: TrainingConfigSchema, output_dir: Path) -> list[str]:
    config_path = output_dir / "submitted_config.json"
    return [sys.executable, str(TRAIN_SCRIPT), "--config-path", str(config_path), "--output-dir", str(output_dir)]


def start_training(config: TrainingConfigSchema) -> TrainStartResponse:
    """Start a training subprocess."""

    task_id = uuid4().hex[:10]
    output_dir = OUTPUT_ROOT / task_id
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "submitted_config.json"
    config_path.write_text(
        json.dumps(config.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    command = _build_command(config, output_dir)
    process = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    TASKS[task_id] = TaskState(
        task_id=task_id,
        process=process,
        output_dir=output_dir,
        config_path=config_path,
    )
    return TrainStartResponse(taskId=task_id, accepted=True, outputDir=str(output_dir))


def get_task_status(task_id: str) -> TaskStatusResponse:
    """Return the status of a training task."""

    task = TASKS[task_id]
    exit_code = task.process.poll()
    summary_path = task.output_dir / "run_summary.json"
    if exit_code is None:
        status = "running"
    elif exit_code == 0:
        status = "completed"
    else:
        status = "failed"

    summary = None
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    return TaskStatusResponse(
        taskId=task_id,
        status=status,
        outputDir=str(task.output_dir),
        summary=summary,
        error=None if status != "failed" else "训练进程异常退出，请检查输出目录。",
    )


def get_task_results(task_id: str) -> dict:
    """Read generated artifacts for one task."""

    task = TASKS[task_id]
    output_dir = task.output_dir
    summary_path = output_dir / "run_summary.json"
    report_path = output_dir / "classification_report.json"

    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    return {
        "taskId": task_id,
        "outputDir": str(output_dir),
        "summary": summary,
        "classificationReport": report,
        "assets": {
            "accuracyCurve": str(output_dir / "accuracy_curve.png"),
            "confusionMatrix": str(output_dir / "confusion_matrix.png"),
            "bestModel": str(output_dir / "best_model.pt"),
        },
    }


def get_latest_available_results() -> dict:
    """Return latest existing result folder for read-only dashboard preview."""

    output_dirs = [path for path in OUTPUT_ROOT.iterdir() if path.is_dir()] if OUTPUT_ROOT.exists() else []
    output_dirs = sorted(output_dirs, key=lambda path: path.stat().st_mtime, reverse=True)
    for directory in output_dirs:
        summary_path = directory / "run_summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            report_path = directory / "classification_report.json"
            report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
            return {
                "taskId": directory.name,
                "outputDir": str(directory),
                "summary": summary,
                "classificationReport": report,
                "assets": {
                    "accuracyCurve": str(directory / "accuracy_curve.png"),
                    "confusionMatrix": str(directory / "confusion_matrix.png"),
                    "bestModel": str(directory / "best_model.pt"),
                },
            }
    return {"taskId": "", "outputDir": "", "summary": {}, "classificationReport": {}, "assets": {}}
