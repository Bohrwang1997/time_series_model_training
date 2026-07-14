"""Training, validation and hyperparameter search utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
import copy
import random
import shutil

import numpy as np
import torch
from torch import nn
from torch.optim import SGD, AdamW, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, LRScheduler
from torch.utils.data import DataLoader

from .data import SequenceDataset
from .model import TransformerClassifier


@dataclass(frozen=True)
class TrialConfig:
    """Single hyperparameter trial definition."""

    sequence_length: int
    num_classes: int
    patch_size: int
    d_model: int
    num_heads: int
    num_layers: int
    ffn_multiplier: int
    dropout: float
    batch_size: int
    learning_rate: float
    optimizer_name: str
    scheduler_name: str
    weight_decay: float
    max_epochs: int
    patience: int

    @property
    def dim_feedforward(self) -> int:
        return self.d_model * self.ffn_multiplier


def set_seed(seed: int) -> None:
    """Make the experiment reproducible."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(True)


def seed_worker(worker_id: int) -> None:
    """Seed dataloader workers deterministically."""

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_trial_configs(
    sequence_length: int,
    num_classes: int,
    patch_sizes: list[int],
    hidden_dims: list[int],
    num_heads_list: list[int],
    depth_list: list[int],
    ffn_multipliers: list[int],
    dropout_list: list[float],
    batch_sizes: list[int],
    learning_rates: list[float],
    optimizer_names: list[str],
    scheduler_names: list[str],
    weight_decay: float,
    max_epochs: int,
    patience: int,
) -> list[TrialConfig]:
    """Create search space using Cartesian product."""

    trial_configs: list[TrialConfig] = []
    for values in product(
        patch_sizes,
        hidden_dims,
        num_heads_list,
        depth_list,
        ffn_multipliers,
        dropout_list,
        batch_sizes,
        learning_rates,
        optimizer_names,
        scheduler_names,
    ):
        (
            patch_size,
            d_model,
            num_heads,
            num_layers,
            ffn_multiplier,
            dropout,
            batch_size,
            learning_rate,
            optimizer_name,
            scheduler_name,
        ) = values
        if d_model % num_heads != 0:
            continue
        if sequence_length % patch_size != 0:
            continue
        trial_configs.append(
            TrialConfig(
                sequence_length=sequence_length,
                num_classes=num_classes,
                patch_size=patch_size,
                d_model=d_model,
                num_heads=num_heads,
                num_layers=num_layers,
                ffn_multiplier=ffn_multiplier,
                dropout=dropout,
                batch_size=batch_size,
                learning_rate=learning_rate,
                optimizer_name=optimizer_name.lower(),
                scheduler_name=scheduler_name.lower(),
                weight_decay=weight_decay,
                max_epochs=max_epochs,
                patience=patience,
            )
        )
    if not trial_configs:
        raise ValueError("No valid hyperparameter combinations were generated.")
    return trial_configs


def _build_dataloaders(
    train_sequences: np.ndarray,
    train_labels: np.ndarray,
    train_one_hot: np.ndarray,
    val_sequences: np.ndarray,
    val_labels: np.ndarray,
    val_one_hot: np.ndarray,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> tuple[DataLoader, DataLoader]:
    train_dataset = SequenceDataset(train_sequences, train_labels, train_one_hot)
    val_dataset = SequenceDataset(val_sequences, val_labels, val_one_hot)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader


def _build_model(config: TrialConfig) -> TransformerClassifier:
    return TransformerClassifier(
        sequence_length=config.sequence_length,
        num_classes=config.num_classes,
        patch_size=config.patch_size,
        d_model=config.d_model,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        dim_feedforward=config.dim_feedforward,
        dropout=config.dropout,
    )


def _build_optimizer(model: nn.Module, config: TrialConfig) -> Optimizer:
    optimizer_name = config.optimizer_name.lower()
    if optimizer_name == "adamw":
        return AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    if optimizer_name == "sgd":
        return SGD(
            model.parameters(),
            lr=config.learning_rate,
            momentum=0.9,
            weight_decay=config.weight_decay,
            nesterov=True,
        )
    raise ValueError(f"Unsupported optimizer: {config.optimizer_name}")


def _build_scheduler(
    optimizer: Optimizer,
    config: TrialConfig,
) -> LRScheduler | None:
    scheduler_name = config.scheduler_name.lower()
    if scheduler_name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=config.max_epochs)
    if scheduler_name == "linear":
        lr_lambda = lambda epoch: max(0.1, 1.0 - epoch / max(1, config.max_epochs))
        return LambdaLR(optimizer, lr_lambda=lr_lambda)
    if scheduler_name in {"none", "constant"}:
        return None
    raise ValueError(f"Unsupported scheduler: {config.scheduler_name}")


def _train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in dataloader:
        sequences = batch["sequence"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(sequences)
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        predictions = torch.argmax(logits, dim=1)
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size

    return {
        "loss": total_loss / max(1, total_samples),
        "accuracy": total_correct / max(1, total_samples),
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, object]:
    """Evaluate model and optionally return predictions."""

    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    predictions_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []

    for batch in dataloader:
        sequences = batch["sequence"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        logits = model(sequences)
        loss = criterion(logits, labels)
        predictions = torch.argmax(logits, dim=1)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size
        predictions_list.append(predictions.cpu().numpy())
        labels_list.append(labels.cpu().numpy())

    y_pred = np.concatenate(predictions_list)
    y_true = np.concatenate(labels_list)
    return {
        "loss": total_loss / max(1, total_samples),
        "accuracy": total_correct / max(1, total_samples),
        "y_pred": y_pred,
        "y_true": y_true,
    }


def _save_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    config: TrialConfig,
    history: dict[str, list[float]],
    metadata: dict,
) -> None:
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "trial_config": asdict(config),
        "history": history,
        **metadata,
    }
    torch.save(checkpoint, checkpoint_path)


def run_trial(
    config: TrialConfig,
    train_sequences: np.ndarray,
    train_labels: np.ndarray,
    train_one_hot: np.ndarray,
    val_sequences: np.ndarray,
    val_labels: np.ndarray,
    val_one_hot: np.ndarray,
    output_dir: str | Path,
    device: str | torch.device,
    seed: int,
    num_workers: int,
    checkpoint_metadata: dict,
    checkpoint_path: str | Path,
) -> dict[str, object]:
    """Train a single trial and save the best checkpoint."""

    output_dir = Path(output_dir)
    checkpoint_path = Path(checkpoint_path)
    device = torch.device(device)
    train_loader, val_loader = _build_dataloaders(
        train_sequences=train_sequences,
        train_labels=train_labels,
        train_one_hot=train_one_hot,
        val_sequences=val_sequences,
        val_labels=val_labels,
        val_one_hot=val_one_hot,
        batch_size=config.batch_size,
        num_workers=num_workers,
        seed=seed,
    )

    model = _build_model(config).to(device)
    optimizer = _build_optimizer(model, config)
    scheduler = _build_scheduler(optimizer, config)
    criterion = nn.CrossEntropyLoss()

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "learning_rate": [],
    }
    best_val_accuracy = float("-inf")
    best_epoch = 0
    epochs_without_improvement = 0
    best_state_dict = None

    for epoch in range(1, config.max_epochs + 1):
        train_metrics = _train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        val_metrics = evaluate_model(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )

        history["train_loss"].append(float(train_metrics["loss"]))
        history["train_accuracy"].append(float(train_metrics["accuracy"]))
        history["val_loss"].append(float(val_metrics["loss"]))
        history["val_accuracy"].append(float(val_metrics["accuracy"]))
        history["learning_rate"].append(float(optimizer.param_groups[0]["lr"]))

        improved = val_metrics["accuracy"] > best_val_accuracy
        if improved:
            best_val_accuracy = float(val_metrics["accuracy"])
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state_dict = copy.deepcopy(model.state_dict())
            _save_checkpoint(
                checkpoint_path=checkpoint_path,
                model=model,
                config=config,
                history=history,
                metadata={
                    **checkpoint_metadata,
                    "best_epoch": best_epoch,
                    "best_val_accuracy": best_val_accuracy,
                },
            )
        else:
            epochs_without_improvement += 1

        if scheduler is not None:
            scheduler.step()

        if epochs_without_improvement >= config.patience:
            break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    train_metrics = evaluate_model(
        model=model,
        dataloader=train_loader,
        criterion=criterion,
        device=device,
    )
    val_metrics = evaluate_model(
        model=model,
        dataloader=val_loader,
        criterion=criterion,
        device=device,
    )

    return {
        "trial_config": asdict(config),
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
        "final_train_accuracy": float(train_metrics["accuracy"]),
        "final_val_accuracy": float(val_metrics["accuracy"]),
        "history": history,
        "y_true": val_metrics["y_true"],
        "y_pred": val_metrics["y_pred"],
        "checkpoint_path": str(checkpoint_path),
    }


def search_hyperparameters(
    trial_configs: list[TrialConfig],
    train_sequences: np.ndarray,
    train_labels: np.ndarray,
    train_one_hot: np.ndarray,
    val_sequences: np.ndarray,
    val_labels: np.ndarray,
    val_one_hot: np.ndarray,
    output_dir: str | Path,
    device: str | torch.device,
    seed: int,
    num_workers: int,
    checkpoint_metadata: dict,
) -> dict[str, object]:
    """Run hyperparameter search and return the best trial."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    search_results: list[dict] = []
    best_result: dict[str, object] | None = None
    temp_checkpoints: list[Path] = []

    for index, config in enumerate(trial_configs, start=1):
        trial_seed = seed + index - 1
        set_seed(trial_seed)
        checkpoint_path = output_dir / f"trial_{index:03d}_best.pt"
        temp_checkpoints.append(checkpoint_path)
        trial_result = run_trial(
            config=config,
            train_sequences=train_sequences,
            train_labels=train_labels,
            train_one_hot=train_one_hot,
            val_sequences=val_sequences,
            val_labels=val_labels,
            val_one_hot=val_one_hot,
            output_dir=output_dir,
            device=device,
            seed=trial_seed,
            num_workers=num_workers,
            checkpoint_metadata=checkpoint_metadata,
            checkpoint_path=checkpoint_path,
        )

        result_row = {
            "trial_index": index,
            **trial_result["trial_config"],
            "best_epoch": trial_result["best_epoch"],
            "best_val_accuracy": trial_result["best_val_accuracy"],
            "final_train_accuracy": trial_result["final_train_accuracy"],
            "final_val_accuracy": trial_result["final_val_accuracy"],
        }
        search_results.append(result_row)

        if best_result is None or (
            trial_result["best_val_accuracy"] > best_result["best_val_accuracy"]
        ):
            best_result = trial_result

    if best_result is None:
        raise RuntimeError("Hyperparameter search did not produce any result.")

    best_checkpoint = Path(best_result["checkpoint_path"])
    final_checkpoint = output_dir / "best_model.pt"
    shutil.copy2(best_checkpoint, final_checkpoint)

    for checkpoint in temp_checkpoints:
        if checkpoint.exists():
            checkpoint.unlink()

    return {
        "best_result": best_result,
        "search_results": search_results,
        "best_checkpoint_path": str(final_checkpoint),
    }
