"""Config-driven training entry for the fine-tuning workbench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.optim import SGD, Adam, AdamW, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from advanced_modules import AdvancedModuleConfig, MoeConfig  # noqa: E402
from sequence_classifier.data import (  # noqa: E402
    load_sequence_dataset,
    prepare_splits,
    save_split_metadata,
)
from sequence_classifier.extensible_model import (  # noqa: E402
    BertStyleSequenceClassifier,
    ExtensibleModelConfig,
    ExtensibleTransformerClassifier,
)
from sequence_classifier.model import TransformerClassifier  # noqa: E402
from sequence_classifier.optim import Lion  # noqa: E402
from sequence_classifier.trainer import (  # noqa: E402
    _build_dataloaders,
    evaluate_model,
    set_seed,
)
from sequence_classifier.visualization import (  # noqa: E402
    save_accuracy_curve,
    save_classification_metrics,
    save_confusion_matrix,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train from a workbench JSON config.")
    parser.add_argument("--config-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    return parser.parse_args()


def _build_model(config: dict) -> nn.Module:
    use_extensions = (
        config["modelFamily"] == "bert"
        or config["moe"]["enabled"]
        or config["advancedModules"]["ropeVariant"] != "none"
        or config["advancedModules"]["gatedMlp"]
        or config["advancedModules"]["ssmHybrid"]
    )
    if not use_extensions and config["modelFamily"] == "transformer":
        return TransformerClassifier(
            sequence_length=4096,
            num_classes=4,
            patch_size=config["patchSize"],
            d_model=config["hiddenDim"],
            num_heads=config["numHeads"],
            num_layers=config["depth"],
            dim_feedforward=config["hiddenDim"] * config["ffnMultiplier"],
            dropout=config["dropout"],
        )

    extensible_config = ExtensibleModelConfig(
        sequence_length=4096,
        num_classes=4,
        patch_size=config["patchSize"],
        d_model=config["hiddenDim"],
        num_heads=config["numHeads"],
        num_layers=config["depth"],
        dim_feedforward=config["hiddenDim"] * config["ffnMultiplier"],
        dropout=config["dropout"],
        model_family=config["modelFamily"],
        advanced=AdvancedModuleConfig(
            rope_variant=config["advancedModules"]["ropeVariant"],
            gated_mlp=config["advancedModules"]["gatedMlp"],
            linear_attention=config["advancedModules"]["linearAttention"],
            ssm_hybrid=config["advancedModules"]["ssmHybrid"],
            sparse_attention=config["advancedModules"]["sparseAttention"],
        ),
        moe=MoeConfig(
            enabled=config["moe"]["enabled"],
            num_experts=config["moe"]["numExperts"],
            top_k=config["moe"]["topK"],
            capacity_factor=config["moe"]["capacityFactor"],
            router_type=config["moe"]["routerType"],
            load_balance_loss_weight=config["moe"]["loadBalanceLossWeight"],
            shared_expert=config["moe"]["sharedExpert"],
        ),
    )
    if config["modelFamily"] == "bert":
        return BertStyleSequenceClassifier(extensible_config)
    return ExtensibleTransformerClassifier(extensible_config)


def _build_optimizer(model: nn.Module, config: dict) -> Optimizer:
    optimizer_name = config["optimizer"]
    kwargs = {"lr": config["learningRate"], "weight_decay": config["weightDecay"]}
    if optimizer_name == "adamw":
        return AdamW(model.parameters(), **kwargs)
    if optimizer_name == "adam":
        return Adam(model.parameters(), **kwargs)
    if optimizer_name == "lion":
        return Lion(model.parameters(), **kwargs)
    if optimizer_name == "sgd":
        return SGD(model.parameters(), momentum=0.9, nesterov=True, **kwargs)
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def _build_scheduler(optimizer: Optimizer, config: dict):
    if config["scheduler"] == "cosine":
        return CosineAnnealingLR(optimizer, T_max=config["epochs"])
    if config["scheduler"] == "linear":
        return LambdaLR(optimizer, lr_lambda=lambda epoch: max(0.1, 1.0 - epoch / max(1, config["epochs"])))
    return None


def _forward_with_aux(model: nn.Module, sequences: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    outputs = model(sequences)
    if isinstance(outputs, tuple):
        return outputs
    return outputs, torch.zeros((), device=sequences.device)


def _train_epoch(model, dataloader, criterion, optimizer, device, aux_weight: float) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for batch in dataloader:
        sequences = batch["sequence"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits, aux_loss = _forward_with_aux(model, sequences)
        loss = criterion(logits, labels) + aux_weight * aux_loss
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        predictions = torch.argmax(logits, dim=1)
        total_correct += (predictions == labels).sum().item()
        total_samples += labels.size(0)
        total_loss += loss.item() * labels.size(0)
    return {
        "loss": total_loss / max(1, total_samples),
        "accuracy": total_correct / max(1, total_samples),
    }


def _evaluate(model, dataloader, criterion, device, aux_weight: float):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    y_true = []
    y_pred = []
    with torch.no_grad():
        for batch in dataloader:
            sequences = batch["sequence"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            logits, aux_loss = _forward_with_aux(model, sequences)
            loss = criterion(logits, labels) + aux_weight * aux_loss
            predictions = torch.argmax(logits, dim=1)
            total_correct += (predictions == labels).sum().item()
            total_samples += labels.size(0)
            total_loss += loss.item() * labels.size(0)
            y_true.append(labels.cpu())
            y_pred.append(predictions.cpu())
    return {
        "loss": total_loss / max(1, total_samples),
        "accuracy": total_correct / max(1, total_samples),
        "y_true": torch.cat(y_true).numpy(),
        "y_pred": torch.cat(y_pred).numpy(),
    }


def main() -> None:
    args = parse_args()
    config = json.loads(Path(args.config_path).read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(config["randomSeed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bundle = load_sequence_dataset(config["datasetPath"], sequence_length=4096, expected_classes=4)
    split_data = prepare_splits(bundle=bundle, val_ratio=0.2, seed=config["randomSeed"])
    save_split_metadata(split_data, output_dir)

    train_loader, val_loader = _build_dataloaders(
        train_sequences=split_data.train_sequences,
        train_labels=split_data.train_labels,
        train_one_hot=split_data.train_one_hot,
        val_sequences=split_data.val_sequences,
        val_labels=split_data.val_labels,
        val_one_hot=split_data.val_one_hot,
        batch_size=config["batchSize"],
        num_workers=config["numWorkers"],
        seed=config["randomSeed"],
    )

    model = _build_model(config).to(device)
    optimizer = _build_optimizer(model, config)
    scheduler = _build_scheduler(optimizer, config)
    criterion = nn.CrossEntropyLoss()
    aux_weight = config["moe"]["loadBalanceLossWeight"] if config["moe"]["enabled"] else 0.0

    history = {"train_accuracy": [], "val_accuracy": [], "train_loss": [], "val_loss": []}
    best_state = None
    best_val_accuracy = -1.0
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, config["epochs"] + 1):
        train_metrics = _train_epoch(model, train_loader, criterion, optimizer, device, aux_weight)
        val_metrics = _evaluate(model, val_loader, criterion, device, aux_weight)
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])

        if val_metrics["accuracy"] > best_val_accuracy:
            best_val_accuracy = float(val_metrics["accuracy"])
            best_epoch = epoch
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if scheduler is not None:
            scheduler.step()
        if patience_counter >= config["earlyStoppingPatience"]:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    final_train = _evaluate(model, train_loader, criterion, device, aux_weight)
    final_val = _evaluate(model, val_loader, criterion, device, aux_weight)

    torch.save({"model_state_dict": model.state_dict(), "config": config}, output_dir / "best_model.pt")
    save_accuracy_curve(history, output_dir)
    save_confusion_matrix(final_val["y_true"], final_val["y_pred"], split_data.class_names, output_dir)
    _, _, report = save_classification_metrics(final_val["y_true"], final_val["y_pred"], split_data.class_names, output_dir)

    run_summary = {
        "dataset_path": str(Path(config["datasetPath"]).resolve()),
        "device": str(device),
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_val_accuracy,
        "final_training_accuracy": float(final_train["accuracy"]),
        "final_validation_accuracy": float(final_val["accuracy"]),
        "macro_avg_f1": report["macro avg"]["f1-score"],
        "weighted_avg_f1": report["weighted avg"]["f1-score"],
        "best_trial_config": config,
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
