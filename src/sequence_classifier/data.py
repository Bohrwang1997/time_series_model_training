"""Data loading and preprocessing for numeric sequence classification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import io
import json
import zipfile

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


@dataclass
class DatasetBundle:
    """Container for loaded sequences and labels."""

    sequences: np.ndarray
    labels: np.ndarray
    one_hot_labels: np.ndarray
    class_names: list[str]
    sample_ids: list[str]


@dataclass
class PreparedSplits:
    """Container for train/validation splits and normalization statistics."""

    train_sequences: np.ndarray
    train_labels: np.ndarray
    val_sequences: np.ndarray
    val_labels: np.ndarray
    train_one_hot: np.ndarray
    val_one_hot: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    class_names: list[str]
    train_sample_ids: list[str]
    val_sample_ids: list[str]


class SequenceDataset(Dataset):
    """PyTorch dataset for standardized numeric sequences."""

    def __init__(
        self,
        sequences: np.ndarray,
        labels: np.ndarray,
        one_hot_labels: np.ndarray,
    ) -> None:
        self.sequences = torch.from_numpy(sequences.astype(np.float32, copy=False))
        self.labels = torch.from_numpy(labels.astype(np.int64, copy=False))
        self.one_hot_labels = torch.from_numpy(
            one_hot_labels.astype(np.float32, copy=False)
        )

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "sequence": self.sequences[index],
            "label": self.labels[index],
            "one_hot_label": self.one_hot_labels[index],
        }


def _parse_sequence(content: str, expected_length: int) -> np.ndarray:
    values = np.fromstring(content, sep=" ", dtype=np.float32)
    if values.size != expected_length:
        values = np.fromstring(content.replace("\n", " "), sep=" ", dtype=np.float32)
    if values.size != expected_length:
        raise ValueError(
            f"Expected sequence length {expected_length}, but got {values.size}."
        )
    return values


def _iter_directory_samples(
    dataset_dir: Path, expected_classes: int
) -> tuple[list[str], Iterable[tuple[str, str]]]:
    class_dirs = sorted(
        [path for path in dataset_dir.iterdir() if path.is_dir()],
        key=lambda path: path.name,
    )
    if len(class_dirs) != expected_classes:
        raise ValueError(
            f"Expected {expected_classes} class folders, found {len(class_dirs)}."
        )

    def generator() -> Iterable[tuple[str, str]]:
        for class_dir in class_dirs:
            for sample_path in sorted(class_dir.glob("*.txt"), key=lambda path: path.name):
                yield class_dir.name, str(sample_path)

    return [path.name for path in class_dirs], generator()


def _iter_zip_samples(
    zip_path: Path, expected_classes: int
) -> tuple[list[str], list[tuple[str, str]]]:
    with zipfile.ZipFile(zip_path, "r") as zip_file:
        class_names = sorted(
            {
                Path(entry.filename).parts[0]
                for entry in zip_file.infolist()
                if not entry.is_dir() and entry.filename.endswith(".txt")
            }
        )
        if len(class_names) != expected_classes:
            raise ValueError(
                f"Expected {expected_classes} class folders in zip, found {len(class_names)}."
            )

        sample_infos = []
        for entry in zip_file.infolist():
            if entry.is_dir() or not entry.filename.endswith(".txt"):
                continue
            parts = Path(entry.filename).parts
            if len(parts) != 2:
                continue
            sample_infos.append((parts[0], entry.filename))

    sample_infos.sort(key=lambda item: (item[0], item[1]))
    return class_names, sample_infos


def load_sequence_dataset(
    dataset_path: str | Path,
    sequence_length: int = 4096,
    expected_classes: int = 4,
) -> DatasetBundle:
    """Load all samples and create one-hot labels."""

    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")

    sequences: list[np.ndarray] = []
    labels: list[int] = []
    sample_ids: list[str] = []

    if dataset_path.is_dir():
        class_names, sample_iter = _iter_directory_samples(
            dataset_path, expected_classes=expected_classes
        )
        label_to_index = {name: idx for idx, name in enumerate(class_names)}
        for class_name, sample_path in sample_iter:
            content = Path(sample_path).read_text(encoding="utf-8").strip()
            sequences.append(_parse_sequence(content, expected_length=sequence_length))
            labels.append(label_to_index[class_name])
            sample_ids.append(sample_path)
    elif dataset_path.suffix.lower() == ".zip":
        class_names, sample_infos = _iter_zip_samples(
            dataset_path, expected_classes=expected_classes
        )
        label_to_index = {name: idx for idx, name in enumerate(class_names)}
        with zipfile.ZipFile(dataset_path, "r") as zip_file:
            for class_name, sample_name in sample_infos:
                with zip_file.open(sample_name, "r") as handle:
                    content = io.TextIOWrapper(handle, encoding="utf-8").read().strip()
                sequences.append(_parse_sequence(content, expected_length=sequence_length))
                labels.append(label_to_index[class_name])
                sample_ids.append(sample_name)
    else:
        raise ValueError("Dataset path must be a directory or a .zip file.")

    label_array = np.asarray(labels, dtype=np.int64)
    one_hot = np.eye(len(class_names), dtype=np.float32)[label_array]
    sequence_array = np.stack(sequences).astype(np.float32)

    return DatasetBundle(
        sequences=sequence_array,
        labels=label_array,
        one_hot_labels=one_hot,
        class_names=class_names,
        sample_ids=sample_ids,
    )


def _standardize_train_val(
    train_sequences: np.ndarray,
    val_sequences: np.ndarray,
    epsilon: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train_sequences.mean(axis=0, keepdims=True)
    std = train_sequences.std(axis=0, keepdims=True)
    std = np.where(std < epsilon, 1.0, std)
    train_scaled = ((train_sequences - mean) / std).astype(np.float32)
    val_scaled = ((val_sequences - mean) / std).astype(np.float32)
    return train_scaled, val_scaled, mean.squeeze(0), std.squeeze(0)


def prepare_splits(
    bundle: DatasetBundle,
    val_ratio: float,
    seed: int,
) -> PreparedSplits:
    """Split data with stratification and standardize using train statistics."""

    indices = np.arange(bundle.labels.shape[0])
    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_ratio,
        random_state=seed,
        shuffle=True,
        stratify=bundle.labels,
    )

    train_sequences = bundle.sequences[train_idx]
    val_sequences = bundle.sequences[val_idx]
    train_labels = bundle.labels[train_idx]
    val_labels = bundle.labels[val_idx]
    train_one_hot = bundle.one_hot_labels[train_idx]
    val_one_hot = bundle.one_hot_labels[val_idx]

    train_scaled, val_scaled, mean, std = _standardize_train_val(
        train_sequences=train_sequences,
        val_sequences=val_sequences,
    )

    return PreparedSplits(
        train_sequences=train_scaled,
        train_labels=train_labels,
        val_sequences=val_scaled,
        val_labels=val_labels,
        train_one_hot=train_one_hot,
        val_one_hot=val_one_hot,
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        class_names=bundle.class_names,
        train_sample_ids=[bundle.sample_ids[idx] for idx in train_idx],
        val_sample_ids=[bundle.sample_ids[idx] for idx in val_idx],
    )


def save_split_metadata(
    split_data: PreparedSplits,
    output_dir: str | Path,
) -> None:
    """Persist split and normalization metadata for reproducibility."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_summary = {
        "class_names": split_data.class_names,
        "train_size": int(split_data.train_labels.shape[0]),
        "val_size": int(split_data.val_labels.shape[0]),
        "train_class_distribution": {
            class_name: int((split_data.train_labels == idx).sum())
            for idx, class_name in enumerate(split_data.class_names)
        },
        "val_class_distribution": {
            class_name: int((split_data.val_labels == idx).sum())
            for idx, class_name in enumerate(split_data.class_names)
        },
        "train_sample_ids": split_data.train_sample_ids,
        "val_sample_ids": split_data.val_sample_ids,
    }

    (output_dir / "split_summary.json").write_text(
        json.dumps(split_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    np.save(output_dir / "train_mean.npy", split_data.mean)
    np.save(output_dir / "train_std.npy", split_data.std)
