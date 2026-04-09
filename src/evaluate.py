from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def plot_k_curve(
    rows: pd.DataFrame,
    figure_path: Path,
    title: str,
) -> None:
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6.5, 4.5))
    for method, chunk in rows.groupby("method"):
        ordered = chunk.sort_values("k")
        plt.plot(ordered["k"], ordered["cv_mean_accuracy"], marker="o", label=method)
    plt.xlabel("k in KNN")
    plt.ylabel("CV mean accuracy")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_path, dpi=200)
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    figure_path: Path,
) -> None:
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    plt.figure(figsize=(10, 8))
    plt.imshow(cm_norm, interpolation="nearest", aspect="auto")
    plt.title("Normalized confusion matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=90, fontsize=6)
    plt.yticks(tick_marks, class_names, fontsize=6)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(figure_path, dpi=220)
    plt.close()


def save_metrics_table(results: Iterable[Dict], csv_path: Path) -> pd.DataFrame:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(list(results))
    df.to_csv(csv_path, index=False)
    return df


def save_summary(summary: Dict, summary_path: Path) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def export_latex_table(df: pd.DataFrame, latex_path: Path) -> None:
    latex_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "method",
        "distance_metric",
        "k",
        "use_scaler",
        "accuracy",
        "macro_f1",
        "cv_mean_accuracy",
        "cv_std_accuracy",
    ]
    available = [c for c in columns if c in df.columns]
    show = df[available].copy()
    for numeric_col in ["accuracy", "macro_f1", "cv_mean_accuracy", "cv_std_accuracy"]:
        if numeric_col in show.columns:
            show[numeric_col] = show[numeric_col].map(lambda x: f"{x:.4f}")
    latex_text = show.to_latex(index=False, escape=True)
    with latex_path.open("w", encoding="utf-8") as f:
        f.write(latex_text)
