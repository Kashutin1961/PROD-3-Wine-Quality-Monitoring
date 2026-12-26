"""One-time held-out assessment of a preselected candidate, without promotion.

Creates a separate registration-ready snapshot; preserves screening artifacts.
Only load trusted joblib files created by this project.
"""
import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from src.validation import LABEL_COLUMN, validate_prepared_data


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def final_evaluate(run_dir, split_dir, comparison_path, output_dir):
    run_dir, split_dir = Path(run_dir), Path(split_dir)
    comparison_path, output_dir = Path(comparison_path), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f'Output already exists: {output_dir}')
    meta = json.loads((run_dir / 'training_metadata.json').read_text(encoding='utf-8'))
    screening = json.loads((run_dir / 'evaluation_metrics.json').read_text(encoding='utf-8'))
    comparison = json.loads(comparison_path.read_text(encoding='utf-8'))
    split = json.loads((split_dir / 'metadata.json').read_text(encoding='utf-8'))
    if meta.get('status') != 'candidate' or screening.get('status') != 'screening_only':
        raise ValueError('Expected a trained candidate with screening-only results')
    if comparison.get('recommendation') != 'eligible_for_manual_review' or comparison.get('promotion_performed') is not False:
        raise ValueError('Optimization procedure has not passed manual-review eligibility')
    if comparison.get('acceptance_policy_id') != comparison.get('acceptance_policy', {}).get('policy_id'):
        raise ValueError('Comparison policy identity mismatch')
    if comparison.get('report_type') != 'nested_grouped_cv_strategy_comparison':
        raise ValueError('Unexpected comparison protocol')
    for key in ('dataset_version', 'split_version', 'source_sha256'):
        if meta.get(key) != split.get(key) or comparison.get(key) != split.get(key):
            raise ValueError(f'Dataset or comparison mismatch: {key}')
    if split.get('split_strategy') != 'grouped':
        raise ValueError('Held-out evaluation requires grouped split')
    for key in ('model_version', 'preset_version', 'dataset_version', 'split_version'):
        if screening.get(key) != meta.get(key):
            raise ValueError(f'Screening metadata mismatch: {key}')
    model_path = run_dir / 'model.joblib'
    if meta.get('model_artifact') != 'model.joblib' or digest(model_path) != meta.get('model_artifact_sha256'):
        raise ValueError('Model artifact checksum mismatch')
    X = pd.read_parquet(split_dir / 'X_test.parquet')
    y = pd.read_parquet(split_dir / 'y_test.parquet')[LABEL_COLUMN]
    validate_prepared_data(X, y)
    if len(X) != split['test_rows'] or int(y.sum()) != split['test_positive']:
        raise ValueError('Held-out data does not match split metadata')
    model = joblib.load(model_path)
    pred = model.predict(X)
    metrics = {
        'model_version': meta['model_version'],
        'preset_version': meta['preset_version'],
        'dataset_version': meta['dataset_version'],
        'split_version': meta['split_version'],
        'evaluated_at_utc': datetime.now(timezone.utc).isoformat(),
        'evaluation_source': 'final_held_out_grouped_test',
        'evaluation_rows': len(X), 'positive_label': 1,
        'accuracy': float(accuracy_score(y, pred)),
        'precision': float(precision_score(y, pred, zero_division=0)),
        'recall': float(recall_score(y, pred, zero_division=0)),
        'f1_score': float(f1_score(y, pred, zero_division=0)),
        'confusion_matrix_labels_0_1': confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        'selection_justification': 'Selected optimization procedure after nested grouped CV; final artifact assessed once on held-out test.',
        'selection_comparison_sha256': digest(comparison_path),
        'acceptance_policy_id': comparison['acceptance_policy_id'],
        'status': 'candidate_evaluated',
        'promotion_performed': False,
    }
    # Save a separate immutable snapshot, not a replacement of screening results.
    output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(model_path, output_dir / 'model.joblib')
    shutil.copy2(run_dir / 'training_metadata.json', output_dir / 'training_metadata.json')
    if (run_dir / 'candidate_preset.json').exists():
        shutil.copy2(run_dir / 'candidate_preset.json', output_dir / 'candidate_preset.json')
    shutil.copy2(run_dir / 'evaluation_metrics.json', output_dir / 'screening_metrics.json')
    (output_dir / 'evaluation_metrics.json').write_text(json.dumps(metrics, indent=2) + '\n', encoding='utf-8')
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', type=Path, default=Path('artifacts/runs/optimized_run_001'))
    p.add_argument('--splits', type=Path, default=Path('data/splits'))
    p.add_argument('--comparison', type=Path, default=Path('artifacts/comparisons/comparison_001.json'))
    p.add_argument('--output', type=Path, default=Path('artifacts/runs/model_v2_final_evaluation'))
    args = p.parse_args()
    print(json.dumps(final_evaluate(args.run_dir, args.splits, args.comparison, args.output), indent=2))


if __name__ == '__main__':
    main()
