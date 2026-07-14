"""Visualization and metrics export utilities."""

from __future__ import annotations

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix


def save_accuracy_curve(history: dict[str, list[float]], output_dir: str | Path) -> Path:
    """Save training/validation accuracy curve."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = output_dir / "accuracy_curve.png"

    epochs = np.arange(1, len(history["train_accuracy"]) + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["train_accuracy"], label="Train Accuracy", linewidth=2)
    plt.plot(epochs, history["val_accuracy"], label="Validation Accuracy", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_path, dpi=200)
    plt.close()
    return figure_path


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_dir: str | Path,
) -> Path:
    """Save confusion matrix figure."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = output_dir / "confusion_matrix.png"

    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(8, 8))
    display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    plt.title("Validation Confusion Matrix")
    plt.tight_layout()
    plt.savefig(figure_path, dpi=200)
    plt.close(fig)
    return figure_path


def save_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_dir: str | Path,
) -> tuple[Path, Path, dict]:
    """Save per-class precision, recall and F1-score."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        digits=4,
        zero_division=0,
    )

    json_path = output_dir / "classification_report.json"
    csv_path = output_dir / "classification_report.csv"

    json_path.write_text(
        json.dumps(report_dict, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    pd.DataFrame(report_dict).transpose().to_csv(csv_path, encoding="utf-8-sig")
    return json_path, csv_path, report_dict


def save_search_results(
    search_results: list[dict],
    output_dir: str | Path,
) -> Path:
    """Save hyperparameter search results."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "search_results.csv"
    pd.DataFrame(search_results).to_csv(csv_path, index=False, encoding="utf-8-sig")
    return csv_path
