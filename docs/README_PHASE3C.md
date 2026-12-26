# Phase 3C: Nested grouped CV comparison

Add `src/compare_candidates.py` and `tests/test_compare_candidates.py` to the existing project. Keep all prior files unchanged.

## Execute

```bash
python -m pytest -q tests/test_compare_candidates.py
python -m pytest -q tests/
python -m src.compare_candidates
cat artifacts/comparisons/comparison_001.json
```

The comparison uses only `X_train` and `y_train`, with 5 outer folds and 3 inner folds, grouping exact duplicate feature vectors. The fixed baseline is compared against the *optimization procedure* (the inner GridSearchCV runs separately in each outer fold). Neither `X_test` nor `y_test` is accessed.

Predeclared review thresholds: pooled out-of-fold F1 improvement >= 0.02, optimized recall >= 0.50, optimized precision >= 0.30. A passing result means **eligible for manual review**, not approved. No registry state is modified.

The report records per-fold metrics, pooled out-of-fold metrics, selected parameters, search grid, and policy. It does not independently validate the already saved `model_v2`, which was fitted on all training data. Keep the held-out test set for a final, one-time assessment after selecting a configuration.

To rerun, specify a fresh `--output` path; existing reports are never overwritten.
