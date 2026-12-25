# Leakage-resistant grouped splitting patch

Replace only `src/data_split.py` and `tests/test_data_preparation.py` in your existing repository.

Run from the project root:

```bash
python -m pytest -q tests/test_validation.py tests/test_data_preparation.py
python -m src.data_split --strategy grouped
cat data/splits/metadata.json
```

The default mode is now `grouped`: exact duplicate feature vectors are kept in one partition, even if labels differ. `StratifiedGroupKFold` approximates an 80/20 class-balanced split, so sizes may not be exactly 1279/320. The split is deterministic for the given seed. Use `--strategy historical` to reproduce the original random stratified split, which may leak duplicates.

**Caution:** Grouped splitting removes *exact-feature duplicate* leakage only. It does not guarantee protection against near-duplicates, time leakage, or other correlated observations. The selected held-out test set must not be reused for hyperparameter selection.
