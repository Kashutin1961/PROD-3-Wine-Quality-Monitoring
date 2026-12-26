"""Evaluate a candidate once on the held-out split; never promote automatically."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from src.train import sha256_file
from src.validation import LABEL_COLUMN, validate_prepared_data


def evaluate_candidate(split_dir: Path, run_dir: Path) -> dict:
    split_dir, run_dir = Path(split_dir), Path(run_dir)
    meta = json.loads((run_dir / 'training_metadata.json').read_text(encoding='utf-8'))
    split_meta = json.loads((split_dir / 'metadata.json').read_text(encoding='utf-8'))
    for field in ('dataset_version', 'split_version', 'source_sha256'):
        if meta[field] != split_meta[field]:
            raise ValueError(f'Evaluation split mismatch: {field}')
    if split_meta['split_strategy'] != 'grouped':
        raise ValueError('Evaluation requires grouped split')
    model_path = run_dir / meta['model_artifact']
    if sha256_file(model_path) != meta['model_artifact_sha256']:
        raise ValueError('Model artifact checksum mismatch')
    X = pd.read_parquet(split_dir / 'X_test.parquet')
    y = pd.read_parquet(split_dir / 'y_test.parquet')[LABEL_COLUMN]
    validate_prepared_data(X, y)
    if len(X) != split_meta['test_rows'] or int(y.sum()) != split_meta['test_positive']:
        raise ValueError('Test data inconsistent with split metadata')
    # Load only models created by this project; joblib/pickle is unsafe for untrusted files.
    model = joblib.load(model_path)
    pred = model.predict(X)
    result = {
        'model_version': meta['model_version'],
        'preset_version': meta['preset_version'],
        'dataset_version': meta['dataset_version'],
        'split_version': meta['split_version'],
        'evaluated_at_utc': datetime.now(timezone.utc).isoformat(),
        'evaluation_rows': len(X),
        'positive_label': 1,
        'accuracy': float(accuracy_score(y, pred)),
        'precision': float(precision_score(y, pred, pos_label=1, zero_division=0)),
        'recall': float(recall_score(y, pred, pos_label=1, zero_division=0)),
        'f1_score': float(f1_score(y, pred, pos_label=1, zero_division=0)),
        'confusion_matrix_labels_0_1': confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        'status': 'candidate_evaluated',
    }
    (run_dir / 'evaluation_metrics.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--splits', type=Path, default=Path('data/splits'))
    p.add_argument('--run-dir', type=Path, default=Path('artifacts/runs/baseline_run_001'))
    a = p.parse_args()
    print(json.dumps(evaluate_candidate(a.splits, a.run_dir), indent=2))


if __name__ == '__main__':
    main()
