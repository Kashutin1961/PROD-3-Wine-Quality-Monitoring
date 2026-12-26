# Phase 3A: Local Model Registry

The registry stores a **copy** of a trained, evaluated candidate in `artifacts/registry/candidates/<model_id>/`. It checks artifact SHA-256 and consistency of model/preset/dataset/split identifiers. It never loads the serialized model.

## Install
Copy `src/model_registry.py`, `tests/test_registry.py`, and this README to the matching locations in your project. Do not replace Phase 1 or Phase 2 files.

From the project root:

```bash
python -m pytest -q tests/test_registry.py
python -m src.model_registry register --source models/candidates/model_v1
python -m src.model_registry active
```

The `active` command should return `null` until explicit promotion. Register only once; duplicate registration is rejected.

After reviewing the baseline metrics and approving it as an initial deployment candidate, run:

```bash
python -m src.model_registry promote --model-id model_v1 --reason "Approved initial monitored baseline" --approve
python -m src.model_registry active
```

Do **not** promote yet if you want to wait for candidate comparison. Promotion is a separate, deliberate decision.

Rollback is available later with `rollback --model-id <previous_id> --reason "..." --approve`, once another model has become active.

## Safety and limits
- Registry is local and single-writer; do not invoke concurrent promotions. For concurrent workers, use a database/transactional registry.
- JSONL history is append-only by convention, not tamper-proof; back it up along with model artifacts.
- The registry does not determine if a model is better. That belongs to the later candidate-comparison step.
- Promotion requires a meaningful reason and explicit `--approve` flag.
- Generated registry contents should stay excluded from Git and be backed up separately.
- Never deserialize untrusted joblib files.
