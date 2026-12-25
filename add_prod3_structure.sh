#!/usr/bin/env bash
set -euo pipefail
# Run from the existing PROD-3-Wine-Quality-Monitoring repository root.
if [[ ! -d .git || ! -d src || ! -d monitoring ]]; then
  echo "ERROR: Run from the existing project root (with .git, src, monitoring)." >&2
  exit 1
fi
mkdir -p tests config/presets data/processed data/splits artifacts/runs artifacts/registry monitoring/grafana/provisioning/datasources monitoring/grafana/provisioning/dashboards
for f in src/validation.py src/data_preparation.py src/data_split.py src/training_strategies.py src/optimize.py src/model_registry.py tests/test_validation.py tests/test_data_preparation.py tests/test_training.py tests/test_registry.py; do
  if [[ ! -e "$f" ]]; then : > "$f"; echo "Created $f"; fi
done
for d in config/presets data/processed data/splits artifacts/runs artifacts/registry monitoring/grafana/provisioning/datasources monitoring/grafana/provisioning/dashboards; do
  if [[ ! -e "$d/.gitkeep" ]]; then : > "$d/.gitkeep"; fi
done
if [[ ! -e config/presets/baseline_rbf_v1.json ]]; then
cat > config/presets/baseline_rbf_v1.json <<'JSON'
{
  "preset_id": "baseline_rbf_v1",
  "model_type": "SVC",
  "preprocessing": {"scaler": "StandardScaler"},
  "hyperparameters": {"kernel": "rbf", "C": 1.0, "gamma": 0.1},
  "target": {"column": "quality", "positive_class_threshold": 7},
  "split": {"test_size": 0.2, "random_state": 42, "stratify": true},
  "training_strategy": "batch",
  "source_project": "DS-ADD-4-Wine-Quality-SVM"
}
JSON
  echo "Created baseline preset"
fi
if [[ ! -e config/training_config.json ]]; then
cat > config/training_config.json <<'JSON'
{
  "default_preset_id": "baseline_rbf_v1",
  "optimize": false,
  "evaluation_primary_metric": "f1",
  "promotion_requires_approval": true
}
JSON
fi
# Do not create an active_model.json until a model is actually trained and approved.
# Do not overwrite existing files, and do not create fake model artifacts.
echo "Done. Inspect with: git status --short && find . -not -path './.git/*' -not -path './.git' | sort"
