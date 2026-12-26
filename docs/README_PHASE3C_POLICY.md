# Phase 3C: Versioned candidate acceptance policy

This refinement applies to the original Phase 3C `src/compare_candidates.py`.

1. Save `apply_phase3c_policy.py` in your project root.
2. From the project root, run `python apply_phase3c_policy.py` **once**.
3. Copy `test_phase3c_policy.py` to `tests/test_phase3c_policy.py`.
4. Run `python -m pytest -q tests/test_phase3c_policy.py tests/test_compare_candidates.py`.
5. Run `python -m pytest -q tests/`.
6. Run `python -m src.compare_candidates` only if `artifacts/comparisons/comparison_001.json` does not already exist. Otherwise supply `--output artifacts/comparisons/comparison_002.json`.

The patch creates `config/candidate_acceptance.json`, removes hardcoded acceptance thresholds, validates policy fields and protocol, and records both the policy ID and a full policy snapshot in the comparison report. The CLI accepts `--policy PATH`. Its outer/inner fold counts default to the JSON configuration. Explicit CLI overrides remain possible and are recorded as the actual evaluation settings in the report.

Do not edit an established policy version after comparisons have been made. Create `candidate_acceptance_v2` for changes and a new comparison report.

No model is promoted by this patch. Existing artifacts and registry state are not modified.
