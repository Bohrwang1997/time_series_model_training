"""Train a Transformer classifier for four-class numeric sequence classification."""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from sequence_classifier.data import (  # noqa: E402
    load_sequence_dataset,
    prepare_splits,
    save_split_metadata,
)
from sequence_classifier.trainer import (  # noqa: E402
    create_trial_configs,
    search_hyperparameters,
    set_seed,
)
from sequence_classifier.visualization import (  # noqa: E402
    save_accuracy_curve,
    save_classification_metrics,
    save_confusion_matrix,
    save_search_results,
)


def parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_str_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def resolve_device(device_argument: str) -> str:
    if device_argument == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_argument


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a Transformer classifier on fixed-length numeric sequences."
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=str(PROJECT_ROOT / "train.zip"),
        help="Path to the dataset directory or zip file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "transformer_run"),
        help="Directory for checkpoints, plots and reports.",
    )
    parser.add_argument("--sequence-length", type=int, default=4096)
    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
    )
    parser.add_argument("--patch-sizes", type=str, default="16")
    parser.add_argument("--hidden-dims", type=str, default="128,256")
    parser.add_argument("--num-heads", type=str, default="4")
    parser.add_argument("--depths", type=str, default="2,4")
    parser.add_argument("--ffn-multipliers", type=str, default="4")
    parser.add_argument("--dropouts", type=str, default="0.1")
    parser.add_argument("--batch-sizes", type=str, default="32")
    parser.add_argument("--learning-rates", type=str, default="1e-3")
    parser.add_argument("--optimizers", type=str, default="adamw,sgd")
    parser.add_argument("--schedulers", type=str, default="cosine,linear")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = resolve_device(args.device)

    dataset_bundle = load_sequence_dataset(
        dataset_path=args.dataset_path,
        sequence_length=args.sequence_length,
        expected_classes=args.num_classes,
    )
    split_data = prepare_splits(
        bundle=dataset_bundle,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    save_split_metadata(split_data=split_data, output_dir=output_dir)

    trial_configs = create_trial_configs(
        sequence_length=args.sequence_length,
        num_classes=args.num_classes,
        patch_sizes=parse_int_list(args.patch_sizes),
        hidden_dims=parse_int_list(args.hidden_dims),
        num_heads_list=parse_int_list(args.num_heads),
        depth_list=parse_int_list(args.depths),
        ffn_multipliers=parse_int_list(args.ffn_multipliers),
        dropout_list=parse_float_list(args.dropouts),
        batch_sizes=parse_int_list(args.batch_sizes),
        learning_rates=parse_float_list(args.learning_rates),
        optimizer_names=parse_str_list(args.optimizers),
        scheduler_names=parse_str_list(args.schedulers),
        weight_decay=args.weight_decay,
        max_epochs=args.max_epochs,
        patience=args.patience,
    )

    search_output = search_hyperparameters(
        trial_configs=trial_configs,
        train_sequences=split_data.train_sequences,
        train_labels=split_data.train_labels,
        train_one_hot=split_data.train_one_hot,
        val_sequences=split_data.val_sequences,
        val_labels=split_data.val_labels,
        val_one_hot=split_data.val_one_hot,
        output_dir=output_dir,
        device=device,
        seed=args.seed,
        num_workers=args.num_workers,
        checkpoint_metadata={
            "class_names": split_data.class_names,
            "train_mean": split_data.mean,
            "train_std": split_data.std,
        },
    )

    best_result = search_output["best_result"]
    search_results_path = save_search_results(
        search_results=search_output["search_results"],
        output_dir=output_dir,
    )
    accuracy_curve_path = save_accuracy_curve(
        history=best_result["history"],
        output_dir=output_dir,
    )
    confusion_matrix_path = save_confusion_matrix(
        y_true=best_result["y_true"],
        y_pred=best_result["y_pred"],
        class_names=split_data.class_names,
        output_dir=output_dir,
    )
    metrics_json_path, metrics_csv_path, report_dict = save_classification_metrics(
        y_true=best_result["y_true"],
        y_pred=best_result["y_pred"],
        class_names=split_data.class_names,
        output_dir=output_dir,
    )

    run_summary = {
        "dataset_path": str(Path(args.dataset_path).resolve()),
        "device": device,
        "seed": args.seed,
        "num_trials": len(trial_configs),
        "best_checkpoint_path": search_output["best_checkpoint_path"],
        "best_trial_config": best_result["trial_config"],
        "best_epoch": best_result["best_epoch"],
        "best_validation_accuracy": best_result["best_val_accuracy"],
        "final_training_accuracy": best_result["final_train_accuracy"],
        "final_validation_accuracy": best_result["final_val_accuracy"],
        "accuracy_curve_path": str(accuracy_curve_path),
        "confusion_matrix_path": str(confusion_matrix_path),
        "classification_report_json": str(metrics_json_path),
        "classification_report_csv": str(metrics_csv_path),
        "search_results_csv": str(search_results_path),
        "macro_avg_f1": report_dict["macro avg"]["f1-score"],
        "weighted_avg_f1": report_dict["weighted avg"]["f1-score"],
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"数据集路径: {Path(args.dataset_path).resolve()}")
    print(f"使用设备: {device}")
    print(f"训练样本数: {split_data.train_labels.shape[0]}")
    print(f"验证样本数: {split_data.val_labels.shape[0]}")
    print(f"超参数组合数: {len(trial_configs)}")
    print(f"最佳验证准确率: {best_result['best_val_accuracy']:.4f}")
    print(f"最终训练准确率: {best_result['final_train_accuracy']:.4f}")
    print(f"最终验证准确率: {best_result['final_val_accuracy']:.4f}")
    print(f"最佳模型权重: {search_output['best_checkpoint_path']}")
    print(f"准确率曲线: {accuracy_curve_path}")
    print(f"混淆矩阵: {confusion_matrix_path}")
    print(f"分类报告(JSON): {metrics_json_path}")
    print(f"分类报告(CSV): {metrics_csv_path}")
    print(f"搜索结果: {search_results_path}")


if __name__ == "__main__":
    main()
