# KNN Distance Metric Project (AwA2)

This project implements the full pipeline for:

1. KNN baseline with Euclidean distance
2. KNN baseline with Manhattan distance
3. Metric learning (NCA) + KNN
4. Ablation studies (k sensitivity, standardization, seed robustness)
5. Report-ready outputs (CSV, JSON, figures, LaTeX table)

## 1) Environment setup

```bash
pip install -r requirements.txt
```

## 2) Run experiments

Quick debug run:

```bash
python src/run_all.py --quick
```

Full run:

```bash
python src/run_all.py
```

Disable progress display:

```bash
python src/run_all.py --no-progress
```

## 3) Output files

- `data/split_seed2026_train60_test40.json`: fixed 60/40 stratified split.
- `outputs/metrics.csv`: all model and ablation metrics.
- `outputs/summary.json`: dataset and best-model summary.
- `outputs/results_table.tex`: LaTeX table for direct report inclusion.
- `outputs/figures/k_sensitivity_curve.png`: k sensitivity plot.
- `outputs/figures/best_model_confusion_matrix.png`: normalized confusion matrix.

## 4) Report integration

The LaTeX report template is under `course_project_report/`.
You can include generated table and figures in `course_project_report/main.tex`.
