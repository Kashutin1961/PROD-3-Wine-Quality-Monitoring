# Phase 1: Data Foundation

This bundle adds five files to the existing project, preserving all other files:
- `src/validation.py`
- `src/data_preparation.py`
- `src/data_split.py`
- `tests/test_validation.py`
- `tests/test_data_preparation.py`

From the project root, after copying files into their matching directories:

```bash
python -m pytest -q tests/test_validation.py tests/test_data_preparation.py
python -m src.data_preparation
python -m src.data_split
```

Outputs: `data/processed/{features,labels}.parquet`, `data/processed/metadata.json`, `data/splits/{X_train,X_test,y_train,y_test}.parquet`, and `data/splits/metadata.json`.

The data split reproduces the historical 80/20 stratified split, threshold 7 and seed 42. `StandardScaler` is intentionally not fitted here. It belongs inside the training pipeline.

Notes: The original data contains duplicate rows; this implementation reports them but does not silently drop them, preserving comparability with the earlier notebook. For a leakage-resistant production evaluation, agree on a duplicate/group handling policy before trusting final scores. The test split must remain untouched during model selection.
