from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class AwA2Data:
    features: np.ndarray
    labels: np.ndarray
    filenames: List[str]
    class_id_to_name: Dict[int, str]


def _read_lines(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_class_mapping(classes_path: Path) -> Dict[int, str]:
    mapping: Dict[int, str] = {}
    for raw in _read_lines(classes_path):
        parts = raw.split()
        class_id = int(parts[0])
        class_name = " ".join(parts[1:])
        mapping[class_id] = class_name
    return mapping


def load_awa2_features(
    features_path: Path,
    labels_path: Path,
    filenames_path: Path,
    classes_path: Path,
) -> AwA2Data:
    features = np.loadtxt(features_path, dtype=np.float32)
    labels = np.loadtxt(labels_path, dtype=np.int64)
    filenames = _read_lines(filenames_path)
    class_mapping = load_class_mapping(classes_path)

    n_samples = features.shape[0]
    if not (len(labels) == len(filenames) == n_samples):
        raise ValueError(
            "Length mismatch among features/labels/filenames: "
            f"{n_samples}/{len(labels)}/{len(filenames)}"
        )

    return AwA2Data(
        features=features,
        labels=labels,
        filenames=filenames,
        class_id_to_name=class_mapping,
    )


def dataset_statistics(labels: np.ndarray) -> Tuple[int, int, np.ndarray]:
    classes, counts = np.unique(labels, return_counts=True)
    return len(labels), len(classes), counts
