from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Sequence

import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, NeighborhoodComponentsAnalysis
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
class NCAKNNResult:
    method: str
    distance_metric: str
    k: int
    weights: str
    n_components: str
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
            "n_components": self.n_components,
            "use_scaler": True,
            "cv_mean_accuracy": self.cv_mean_accuracy,
            "cv_std_accuracy": self.cv_std_accuracy,
        }
        payload.update(metrics)
        return payload


def run_nca_knn_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    *,
    n_components_grid: Sequence,
    neighbor_grid: Sequence[int],
    weights_grid: Sequence[str],
    cv_splits: int,
    cv_shuffle: bool,
    cv_random_state: int,
    max_iter: int,
    tol: float,
    init: str,
    nca_random_state: int,
    search_verbose: int = 0,
) -> NCAKNNResult:
    cv = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=cv_shuffle,
        random_state=cv_random_state,
    )

    nca = NeighborhoodComponentsAnalysis(
        max_iter=max_iter,
        tol=tol,
        init=init,
        random_state=nca_random_state,
    )
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("nca", nca),
            ("knn", KNeighborsClassifier(metric="euclidean")),
        ]
    )
    grid_params = {
        "nca__n_components": [
            None if c == "full" else int(c) for c in n_components_grid
        ],
        "knn__n_neighbors": [int(k) for k in neighbor_grid],
        "knn__weights": list(weights_grid),
    }
    search = GridSearchCV(
        estimator=pipe,
        param_grid=grid_params,
        scoring="accuracy",
        n_jobs=-1,
        cv=cv,
        refit=True,
        return_train_score=False,
        verbose=search_verbose,
    )
    search.fit(X_train, y_train)
    y_pred = search.predict(X_test)

    std = float(search.cv_results_["std_test_score"][search.best_index_])
    best_n_components = search.best_params_["nca__n_components"]
    return NCAKNNResult(
        method="NCA+KNN",
        distance_metric="learned-euclidean",
        k=int(search.best_params_["knn__n_neighbors"]),
        weights=str(search.best_params_["knn__weights"]),
        n_components="full" if best_n_components is None else str(best_n_components),
        cv_mean_accuracy=float(search.best_score_),
        cv_std_accuracy=std,
        y_pred=y_pred,
    )


def run_nca_k_sensitivity(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    best_n_components: str,
    neighbor_grid: Sequence[int],
    cv_splits: int,
    cv_shuffle: bool,
    cv_random_state: int,
    max_iter: int,
    tol: float,
    init: str,
    nca_random_state: int,
    show_progress: bool = False,
) -> List[Dict]:
    cv = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=cv_shuffle,
        random_state=cv_random_state,
    )
    n_components = None if best_n_components == "full" else int(best_n_components)
    rows: List[Dict] = []
    for k in _iter_with_progress(
        neighbor_grid,
        total=len(neighbor_grid),
        desc="K sensitivity (NCA+KNN)",
        show_progress=show_progress,
    ):
        model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "nca",
                    NeighborhoodComponentsAnalysis(
                        n_components=n_components,
                        max_iter=max_iter,
                        tol=tol,
                        init=init,
                        random_state=nca_random_state,
                    ),
                ),
                ("knn", KNeighborsClassifier(metric="euclidean", n_neighbors=int(k))),
            ]
        )
        scores = cross_val_score(
            model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1
        )
        rows.append(
            {
                "method": "NCA+KNN",
                "distance_metric": "learned-euclidean",
                "k": int(k),
                "cv_mean_accuracy": float(np.mean(scores)),
                "cv_std_accuracy": float(np.std(scores)),
            }
        )
    return rows
