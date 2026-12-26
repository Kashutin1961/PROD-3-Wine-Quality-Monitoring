# Phase 3B: Optional hyperparameter optimization

Install `src/optimize.py` in the existing repository. It does not replace Phase 1/2/3A files.

Run from WSL project root:

```bash
python -m src.optimize
cat artifacts/runs/optimized_run_001/evaluation_metrics.json
```

The search uses only `data/splits/X_train.parquet` and `y_train.parquet`, with `StratifiedGroupKFold` (5 folds) and exact-feature grouping. Search covers `C`, `gamma`, and `class_weight`; the baseline RBF SVM is unchanged. It saves a fitted candidate, derived preset, and training/CV metrics under `artifacts/runs/optimized_run_001`.

**Do not promote based on these results alone.** The candidate's CV metric is a *screening estimate*: its hyperparameters were selected using the same folds. A separate validation protocol (or nested CV) is needed before promotion. Do not repeatedly evaluate or select models using the held-out test set. The baseline's historical held-out metrics are not directly comparable to this training-CV score.

To rerun, choose a fresh `--run-dir` and `--model-version` to preserve previous artifacts.
