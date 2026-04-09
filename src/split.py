from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np


@dataclass
class DataSplit:
    train_idx: np.ndarray
    test_idx: np.ndarray
    seed: int
    train_size: float
    test_size: float


def make_stratified_split(
    y: np.ndarray,
    train_size: float = 0.6,
    test_size: float = 0.4,
    seed: int = 2026,
) -> DataSplit:
    if abs((train_size + test_size) - 1.0) > 1e-8:
        raise ValueError("train_size + test_size must equal 1.0")

    rng = np.random.default_rng(seed)
    train_parts = []
    test_parts = []
    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        perm = rng.permutation(cls_idx)
        n_train = int(round(len(cls_idx) * train_size))
        n_train = max(1, min(n_train, len(cls_idx) - 1))
        train_parts.append(np.sort(perm[:n_train]))
        test_parts.append(np.sort(perm[n_train:]))

    train_idx = np.concatenate(train_parts)
    test_idx = np.concatenate(test_parts)
    train_idx = np.sort(train_idx)
    test_idx = np.sort(test_idx)
    return DataSplit(
        train_idx=np.asarray(train_idx, dtype=np.int64),
        test_idx=np.asarray(test_idx, dtype=np.int64),
        seed=seed,
        train_size=train_size,
        test_size=test_size,
    )


def save_split(path: Path, split: DataSplit) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "seed": split.seed,
        "train_size": split.train_size,
        "test_size": split.test_size,
        "train_idx": split.train_idx.tolist(),
        "test_idx": split.test_idx.tolist(),
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_split(path: Path) -> DataSplit:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return DataSplit(
        train_idx=np.asarray(payload["train_idx"], dtype=np.int64),
        test_idx=np.asarray(payload["test_idx"], dtype=np.int64),
        seed=int(payload["seed"]),
        train_size=float(payload["train_size"]),
        test_size=float(payload["test_size"]),
    )


def ensure_split(
    y: np.ndarray,
    split_path: Path,
    train_size: float,
    test_size: float,
    seed: int,
) -> DataSplit:
    if split_path.exists():
        split = load_split(split_path)
        if split.seed == seed and split.train_size == train_size and split.test_size == test_size:
            return split
    split = make_stratified_split(
        y=y,
        train_size=train_size,
        test_size=test_size,
        seed=seed,
    )
    save_split(split_path, split)
    return split
