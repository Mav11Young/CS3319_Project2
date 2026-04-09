from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from data_io import dataset_statistics, load_awa2_features
from evaluate import (
    export_latex_table,
    plot_confusion_matrix,
    plot_k_curve,
    save_metrics_table,
    save_summary,
)
from knn_baselines import run_k_sensitivity, run_knn_grid_search
from metric_learning import run_nca_k_sensitivity, run_nca_knn_search
from split import ensure_split


def load_yaml(path: Path) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to read configs/experiment.yaml. "
            "Please run: pip install pyyaml"
        ) from exc
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(root: Path, raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else root / p


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run AwA2 KNN distance-metric experiments."
    )
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use a smaller search space for fast debugging.",
    )
    parser.add_argument(
        "--no-progress", action="store_true", help="Disable progress bars/logs."
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = load_yaml(resolve_path(root, args.config))

    seed = int(cfg["seed"])
    data_cfg = cfg["data"]
    split_cfg = cfg["split"]
    cv_cfg = cfg["cv"]
    knn_cfg = cfg["knn"]
    nca_cfg = cfg["nca"]
    ablation_cfg = cfg["ablation"]
    out_cfg = cfg["output"]
    show_progress = not args.no_progress

    stage_total = 8 if bool(nca_cfg["enabled"]) else 7
    stage_counter = {"done": 0}
    stage_start_time = time.monotonic()

    def stage(message: str) -> None:
        stage_counter["done"] += 1
        done = stage_counter["done"]
        elapsed = max(time.monotonic() - stage_start_time, 1e-8)
        avg = elapsed / done
        remaining = avg * max(stage_total - done, 0)
        print(
            f"[Stage {done}/{stage_total}] {message} "
            f"| elapsed {elapsed:6.1f}s | eta {remaining:6.1f}s"
        )

    stage("Loading AwA2 features")
    feature_data = load_awa2_features(
        features_path=resolve_path(root, data_cfg["features_path"]),
        labels_path=resolve_path(root, data_cfg["labels_path"]),
        filenames_path=resolve_path(root, data_cfg["filenames_path"]),
        classes_path=resolve_path(root, data_cfg["classes_path"]),
    )

    total_samples, total_classes, class_counts = dataset_statistics(feature_data.labels)
    stage("Preparing fixed train/test split")
    split = ensure_split(
        y=feature_data.labels,
        split_path=resolve_path(root, data_cfg["split_path"]),
        train_size=float(split_cfg["train_size"]),
        test_size=float(split_cfg["test_size"]),
        seed=seed,
    )

    X_train = feature_data.features[split.train_idx]
    y_train = feature_data.labels[split.train_idx]
    X_test = feature_data.features[split.test_idx]
    y_test = feature_data.labels[split.test_idx]

    neighbor_grid = [1, 3, 5] if args.quick else list(knn_cfg["n_neighbors"])
    weights_grid = ["uniform", "distance"]
    cv_splits = 3 if args.quick else int(cv_cfg["n_splits"])
    cv_shuffle = bool(cv_cfg["shuffle"])
    cv_random_state = int(cv_cfg["random_state"])

    all_results: List[Dict] = []
    k_curve_rows: List[Dict] = []

    stage("Running KNN baselines (Euclidean/Manhattan)")
    for metric in knn_cfg["metrics"]:
        baseline = run_knn_grid_search(
            X_train,
            y_train,
            X_test,
            metric=metric,
            neighbor_grid=neighbor_grid,
            weights_grid=weights_grid,
            cv_splits=cv_splits,
            cv_shuffle=cv_shuffle,
            cv_random_state=cv_random_state,
            use_scaler=True,
            show_progress=show_progress,
        )
        all_results.append(baseline.to_dict(y_test))
        k_curve_rows.extend(
            run_k_sensitivity(
                X_train,
                y_train,
                metric=metric,
                neighbor_grid=neighbor_grid,
                cv_splits=cv_splits,
                cv_shuffle=cv_shuffle,
                cv_random_state=cv_random_state,
                use_scaler=True,
                show_progress=show_progress,
            )
        )

    best_nca_result = None
    if bool(nca_cfg["enabled"]):
        stage("Running metric learning (NCA + KNN)")
        nca_result = run_nca_knn_search(
            X_train,
            y_train,
            X_test,
            n_components_grid=[32, 64] if args.quick else list(nca_cfg["n_components"]),
            neighbor_grid=neighbor_grid,
            weights_grid=weights_grid,
            cv_splits=cv_splits,
            cv_shuffle=cv_shuffle,
            cv_random_state=cv_random_state,
            max_iter=100 if args.quick else int(nca_cfg["max_iter"]),
            tol=float(nca_cfg["tol"]),
            init=str(nca_cfg["init"]),
            nca_random_state=int(nca_cfg["random_state"]),
            search_verbose=2 if show_progress else 0,
        )
        all_results.append(nca_result.to_dict(y_test))
        best_nca_result = nca_result
        k_curve_rows.extend(
            run_nca_k_sensitivity(
                X_train,
                y_train,
                best_n_components=nca_result.n_components,
                neighbor_grid=neighbor_grid,
                cv_splits=cv_splits,
                cv_shuffle=cv_shuffle,
                cv_random_state=cv_random_state,
                max_iter=100 if args.quick else int(nca_cfg["max_iter"]),
                tol=float(nca_cfg["tol"]),
                init=str(nca_cfg["init"]),
                nca_random_state=int(nca_cfg["random_state"]),
                show_progress=show_progress,
            )
        )

    # Standardization ablation: compare with/without scaler for L1/L2 KNN.
    stage("Running ablation: standardization impact")
    for use_scaler in ablation_cfg["standardization"]:
        for metric in knn_cfg["metrics"]:
            res = run_knn_grid_search(
                X_train,
                y_train,
                X_test,
                metric=metric,
                neighbor_grid=neighbor_grid,
                weights_grid=weights_grid,
                cv_splits=cv_splits,
                cv_shuffle=cv_shuffle,
                cv_random_state=cv_random_state,
                use_scaler=bool(use_scaler),
                show_progress=show_progress,
            )
            row = res.to_dict(y_test)
            row["method"] = f"Ablation-{metric}-scaler-{bool(use_scaler)}"
            all_results.append(row)

    # Seed robustness ablation for Euclidean baseline.
    stage("Running ablation: seed robustness")
    for seed_item in ablation_cfg["seeds"]:
        split_seed = ensure_split(
            y=feature_data.labels,
            split_path=resolve_path(
                root, f"data/split_seed{int(seed_item)}_train60_test40.json"
            ),
            train_size=float(split_cfg["train_size"]),
            test_size=float(split_cfg["test_size"]),
            seed=int(seed_item),
        )
        X_train_seed = feature_data.features[split_seed.train_idx]
        y_train_seed = feature_data.labels[split_seed.train_idx]
        X_test_seed = feature_data.features[split_seed.test_idx]
        y_test_seed = feature_data.labels[split_seed.test_idx]
        res = run_knn_grid_search(
            X_train_seed,
            y_train_seed,
            X_test_seed,
            metric="euclidean",
            neighbor_grid=neighbor_grid,
            weights_grid=weights_grid,
            cv_splits=cv_splits,
            cv_shuffle=cv_shuffle,
            cv_random_state=cv_random_state,
            use_scaler=True,
            show_progress=show_progress,
        )
        row = res.to_dict(y_test_seed)
        row["method"] = f"SeedRobustness-Euclidean-seed-{int(seed_item)}"
        all_results.append(row)

    stage("Saving metrics and plotting figures")
    metrics_df = save_metrics_table(
        all_results, resolve_path(root, out_cfg["metrics_csv"])
    )
    export_latex_table(metrics_df, resolve_path(root, out_cfg["latex_table_path"]))

    k_curve_df = pd.DataFrame(k_curve_rows)
    plot_k_curve(
        k_curve_df,
        resolve_path(root, out_cfg["figures_dir"]) / "k_sensitivity_curve.png",
        title="K sensitivity across Euclidean/Manhattan/NCA",
    )

    # Plot confusion matrix for the best non-ablation model.
    stage("Selecting best model and confusion matrix")
    core_df = metrics_df[
        ~metrics_df["method"].str.startswith(("Ablation-", "SeedRobustness-"))
    ]
    best_row = core_df.sort_values("accuracy", ascending=False).iloc[0]
    class_names = [
        feature_data.class_id_to_name[i]
        for i in sorted(feature_data.class_id_to_name.keys())
    ]

    if best_row["method"] == "NCA+KNN" and best_nca_result is not None:
        y_pred_best = best_nca_result.y_pred
    elif "manhattan" in best_row["method"]:
        tmp = run_knn_grid_search(
            X_train,
            y_train,
            X_test,
            metric="manhattan",
            neighbor_grid=[int(best_row["k"])],
            weights_grid=[str(best_row["weights"])],
            cv_splits=cv_splits,
            cv_shuffle=cv_shuffle,
            cv_random_state=cv_random_state,
            use_scaler=bool(best_row["use_scaler"]),
            show_progress=False,
        )
        y_pred_best = tmp.y_pred
    else:
        tmp = run_knn_grid_search(
            X_train,
            y_train,
            X_test,
            metric="euclidean",
            neighbor_grid=[int(best_row["k"])],
            weights_grid=[str(best_row["weights"])],
            cv_splits=cv_splits,
            cv_shuffle=cv_shuffle,
            cv_random_state=cv_random_state,
            use_scaler=bool(best_row["use_scaler"]),
            show_progress=False,
        )
        y_pred_best = tmp.y_pred

    plot_confusion_matrix(
        y_true=y_test,
        y_pred=y_pred_best,
        class_names=class_names,
        figure_path=resolve_path(root, out_cfg["figures_dir"])
        / "best_model_confusion_matrix.png",
    )

    stage("Writing summary artifacts")
    summary = {
        "dataset": {
            "n_samples": int(total_samples),
            "n_classes": int(total_classes),
            "min_class_count": int(np.min(class_counts)),
            "max_class_count": int(np.max(class_counts)),
            "feature_dim": int(feature_data.features.shape[1]),
        },
        "split": {
            "train_size": float(split_cfg["train_size"]),
            "test_size": float(split_cfg["test_size"]),
            "seed": seed,
            "train_count": int(len(split.train_idx)),
            "test_count": int(len(split.test_idx)),
        },
        "best_core_model": best_row.to_dict(),
    }
    save_summary(summary, resolve_path(root, out_cfg["summary_json"]))

    print("Experiment finished.")
    print(f"Saved metrics: {resolve_path(root, out_cfg['metrics_csv'])}")
    print(f"Saved summary: {resolve_path(root, out_cfg['summary_json'])}")


if __name__ == "__main__":
    main()
