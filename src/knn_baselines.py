from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import time
from typing import Dict, List, Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _iter_with_progress(items, total: int, desc: str, show_progress: bool):
    if not show_progress:
        for item in items:
            yield item
        return

    try:
        from tqdm.auto import tqdm  # type: ignore

        yield from tqdm(
            items,
            total=total,
            desc=desc,
            leave=False,
            unit="task",
            dynamic_ncols=True,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        )
    except Exception:
        start = time.monotonic()
        for idx, item in enumerate(items, start=1):
            elapsed = max(time.monotonic() - start, 1e-8)
            avg = elapsed / idx
            remaining = avg * max(total - idx, 0)
            print(
                f"[{desc}] {idx}/{total} | elapsed {elapsed:6.1f}s | eta {remaining:6.1f}s",
                end="\r",
            )
            yield item
        print()


@dataclass
class KNNResult:
    method: str
    distance_metric: str
    k: int
    weights: str
    use_scaler: bool
    cv_mean_accuracy: float
    cv_std_accuracy: float
    y_pred: np.ndarray

    def to_dict(self, y_true: np.ndarray) -> Dict:
        from evaluate import compute_metrics

        metrics = compute_metrics(y_true, self.y_pred)
        payload = {
            "method": self.method,
            "distance_metric": self.distance_metric,
            "k": self.k,
            "weights": self.weights,
            "use_scaler": self.use_scaler,
            "cv_mean_accuracy": self.cv_mean_accuracy,
            "cv_std_accuracy": self.cv_std_accuracy,
        }
        payload.update(metrics)
        return payload


def _build_knn_pipeline(
    n_neighbors: int,
    weights: str,
    metric: str,
    use_scaler: bool,
) -> Pipeline:
    steps = []
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(
        (
            "knn",
            KNeighborsClassifier(
                n_neighbors=n_neighbors,
                weights=weights,
                metric=metric,
            ),
        )
    )
    return Pipeline(steps=steps)


def run_knn_grid_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    *,
    metric: str,
    neighbor_grid: Sequence[int],
    weights_grid: Sequence[str],
    cv_splits: int,
    cv_shuffle: bool,
    cv_random_state: int,
    use_scaler: bool = True,
    show_progress: bool = False,
) -> KNNResult:
    cv = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=cv_shuffle,
        random_state=cv_random_state,
    )

    best = None
    candidates = list(product(neighbor_grid, weights_grid))
    desc = f"KNN grid ({metric}, scaler={use_scaler})"
    for n_neighbors, weights in _iter_with_progress(
        candidates, total=len(candidates), desc=desc, show_progress=show_progress
    ):
        model = _build_knn_pipeline(
            n_neighbors=n_neighbors,
            weights=weights,
            metric=metric,
            use_scaler=use_scaler,
        )
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))
        if best is None or mean_score > best["score"]:
            best = {
                "score": mean_score,
                "std": std_score,
                "k": int(n_neighbors),
                "weights": weights,
            }

    assert best is not None
    final_model = _build_knn_pipeline(
        n_neighbors=best["k"],
        weights=best["weights"],
        metric=metric,
        use_scaler=use_scaler,
    )
    final_model.fit(X_train, y_train)
    y_pred = final_model.predict(X_test)

    return KNNResult(
        method=f"KNN-{metric}",
        distance_metric=metric,
        k=best["k"],
        weights=best["weights"],
        use_scaler=use_scaler,
        cv_mean_accuracy=best["score"],
        cv_std_accuracy=best["std"],
        y_pred=y_pred,
    )


def run_k_sensitivity(
    X_train: np.ndarray,
    y_train: np.ndarray,
    metric: str,
    neighbor_grid: Sequence[int],
    cv_splits: int,
    cv_shuffle: bool,
    cv_random_state: int,
    use_scaler: bool = True,
    show_progress: bool = False,
) -> List[Dict]:
    cv = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=cv_shuffle,
        random_state=cv_random_state,
    )
    rows: List[Dict] = []
    desc = f"K sensitivity ({metric}, scaler={use_scaler})"
    for n_neighbors in _iter_with_progress(
        neighbor_grid,
        total=len(neighbor_grid),
        desc=desc,
        show_progress=show_progress,
    ):
        model = _build_knn_pipeline(
            n_neighbors=n_neighbors,
            weights="uniform",
            metric=metric,
            use_scaler=use_scaler,
        )
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        rows.append(
            {
                "method": f"KNN-{metric}",
                "distance_metric": metric,
                "k": int(n_neighbors),
                "cv_mean_accuracy": float(np.mean(scores)),
                "cv_std_accuracy": float(np.std(scores)),
            }
        )
    return rows
