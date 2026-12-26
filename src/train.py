"""Train a candidate model using a versioned preset and saved training split."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from src.training_strategies import build_model
from src.validation import LABEL_COLUMN, validate_prepared_data


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def train_candidate(split_dir: Path, preset_path: Path, run_dir: Path, model_version='model_v1') -> dict:
    split_dir, preset_path, run_dir = map(Path, (split_dir, preset_path, run_dir))
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f'Run directory is not empty: {run_dir}')
    preset = json.loads(preset_path.read_text(encoding='utf-8'))
    split_meta = json.loads((split_dir / 'metadata.json').read_text(encoding='utf-8'))
    if preset.get('target', {}).get('positive_class_threshold') != split_meta.get('target_threshold'):
        raise ValueError('Preset target threshold does not match split metadata')
    if split_meta.get('split_strategy') != 'grouped':
        raise ValueError('Baseline training requires grouped split; historical split is not approved')
    if split_meta.get('split_version') != 'grouped_v1' or not split_meta.get('dataset_version'):
        raise ValueError('Missing or incompatible dataset/split version')
    X = pd.read_parquet(split_dir / 'X_train.parquet')
    y = pd.read_parquet(split_dir / 'y_train.parquet')[LABEL_COLUMN]
    validate_prepared_data(X, y)
    if y.nunique() != 2 or len(X) != split_meta['train_rows'] or int(y.sum()) != split_meta['train_positive']:
        raise ValueError('Training data inconsistent with split metadata')
    model = build_model(preset)
    model.fit(X, y)
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / 'model.joblib'
    joblib.dump(model, model_path)
    metadata = {
        'model_version': model_version,
        'preset_version': preset['preset_id'],
        'dataset_version': split_meta['dataset_version'],
        'split_version': split_meta['split_version'],
        'source_sha256': split_meta['source_sha256'],
        'training_strategy': preset['training_strategy'],
        'hyperparameters': preset['hyperparameters'],
        'training_timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'training_rows': len(X),
        'sklearn_version': sklearn.__version__,
        'model_artifact': 'model.joblib',
        'model_artifact_sha256': sha256_file(model_path),
        'status': 'candidate',
    }
    (run_dir / 'training_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    return metadata


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--splits', type=Path, default=Path('data/splits'))
    p.add_argument('--preset', type=Path, default=Path('config/presets/baseline_rbf_v1.json'))
    p.add_argument('--run-dir', type=Path, default=Path('artifacts/runs/baseline_run_001'))
    p.add_argument('--model-version', default='model_v1')
    a = p.parse_args()
    print(json.dumps(train_candidate(a.splits, a.preset, a.run_dir, a.model_version), indent=2))


if __name__ == '__main__':
    main()
