# PROD-3 Phase 2: baseline RBF SVM

Copy `src/{training_strategies,train,evaluate}.py` and `tests/test_training.py` into the corresponding directories of your existing repository. These replace the empty placeholders; do not replace Phase 1 files.

From your WSL project root with `prod3_monitoring` active:

```bash
python -m pytest -q tests/test_validation.py tests/test_data_preparation.py tests/test_training.py
python -m src.train
python -m src.evaluate
cat artifacts/runs/baseline_run_001/training_metadata.json
cat artifacts/runs/baseline_run_001/evaluation_metrics.json
```

Training only uses `X_train` and `y_train`; evaluation uses the grouped held-out test set. The model is a candidate and **is not automatically activated**. Model serialization includes the fitted `StandardScaler` and RBF `SVC` together. The run directory is protected against overwriting. To rerun, use a **new** `--run-dir` and `--model-version`.

`dataset_v1` and `grouped_v1` are provisional human-readable identifiers; the source hash is also recorded. Before production retraining, strengthen dataset/split identity and artifact integrity checks (including hashes for split Parquet files), and use a separate validation set for candidate selection. Do not repeatedly tune against the held-out test set.

`joblib.load` uses pickle semantics. Never load untrusted model artifacts.
