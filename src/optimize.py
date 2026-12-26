"""Grouped-CV SVM optimization, without access to the held-out test set."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from pandas.util import hash_pandas_object
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict, GridSearchCV

from src.training_strategies import build_model
from src.validation import LABEL_COLUMN, validate_prepared_data
from src.train import sha256_file

SEARCH_GRID = {
    'classifier__C': [0.1, 1.0, 10.0],
    'classifier__gamma': [0.01, 0.1, 1.0],
    'classifier__class_weight': [None, 'balanced'],
}


def _metrics(y, predicted):
    return {
        'accuracy': float(accuracy_score(y, predicted)),
        'precision': float(precision_score(y, predicted, zero_division=0)),
        'recall': float(recall_score(y, predicted, zero_division=0)),
        'f1_score': float(f1_score(y, predicted, zero_division=0)),
    }


def optimize_candidate(split_dir, preset_path, run_dir, model_version='model_v2', folds=5):
    split_dir, preset_path, run_dir = map(Path, (split_dir, preset_path, run_dir))
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f'Run directory already contains files: {run_dir}')
    preset = json.loads(preset_path.read_text(encoding='utf-8'))
    split_meta = json.loads((split_dir / 'metadata.json').read_text(encoding='utf-8'))
    if split_meta.get('split_strategy') != 'grouped' or split_meta.get('target_threshold') != preset['target']['positive_class_threshold']:
        raise ValueError('Requires grouped split with matching target threshold')
    X = pd.read_parquet(split_dir / 'X_train.parquet')
    y = pd.read_parquet(split_dir / 'y_train.parquet')[LABEL_COLUMN]
    validate_prepared_data(X, y)
    if len(X) != split_meta['train_rows'] or int(y.sum()) != split_meta['train_positive']:
        raise ValueError('Training data does not match split metadata')
    if y.nunique() != 2 or folds < 2:
        raise ValueError('Need two classes and at least two folds')
    groups = hash_pandas_object(X, index=False)
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
    splits = list(cv.split(X, y, groups))
    if any(y.iloc[train].nunique() < 2 or y.iloc[val].nunique() < 2 for train, val in splits):
        raise ValueError('Each grouped CV fold must contain both classes')
    baseline = build_model(preset)
    # Out-of-fold predictions are for comparison, not for the final held-out test.
    base_pred = cross_val_predict(baseline, X, y, cv=splits, n_jobs=1)
    base_metrics = _metrics(y, base_pred)
    search = GridSearchCV(build_model(preset), SEARCH_GRID, scoring='f1', cv=splits, n_jobs=1, refit=True)
    search.fit(X, y)
    best = search.best_estimator_
    # Nested CV is needed for an unbiased estimate of search performance.
    # Here the best hyperparameters are evaluated on the same folds for a screening comparison only.
    candidate_pred = cross_val_predict(best, X, y, cv=splits, n_jobs=1)
    candidate_metrics = _metrics(y, candidate_pred)
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / 'model.joblib'
    joblib.dump(best, model_path)
    optimized_params = best.named_steps['classifier'].get_params()
    preset_new = {
        **preset,
        'preset_id': f'{model_version}_optimized_preset',
        'hyperparameters': {
            'kernel': optimized_params['kernel'],
            'C': optimized_params['C'],
            'gamma': optimized_params['gamma'],
            'class_weight': optimized_params['class_weight'],
        },
        'derived_from_preset': preset['preset_id'],
    }
    (run_dir / 'candidate_preset.json').write_text(json.dumps(preset_new, indent=2) + '\n')
    meta = {
        'model_version': model_version, 'preset_version': preset_new['preset_id'],
        'dataset_version': split_meta['dataset_version'], 'split_version': split_meta['split_version'],
        'source_sha256': split_meta['source_sha256'], 'training_strategy': 'batch',
        'hyperparameters': preset_new['hyperparameters'],
        'training_timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'training_rows': len(X), 'sklearn_version': sklearn.__version__,
        'model_artifact': 'model.joblib', 'model_artifact_sha256': sha256_file(model_path),
        'status': 'candidate',
    }
    (run_dir / 'training_metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    comparison = {
        'model_version': model_version, 'preset_version': preset_new['preset_id'],
        'dataset_version': split_meta['dataset_version'], 'split_version': split_meta['split_version'],
        'status': 'screening_only', 'evaluation_source': 'training_grouped_cv_screening',
        'positive_label': 1, 'cv_folds': folds,
        'selection_metric': 'f1', 'baseline_cv': base_metrics,
        'candidate_cv': candidate_metrics, 'best_params': search.best_params_,
        'best_grid_cv_f1': float(search.best_score_),
        'comparison_note': 'Screening only: optimized candidate selection and CV evaluation reuse folds; do not treat as independent validation.',
        **candidate_metrics,
    }
    (run_dir / 'evaluation_metrics.json').write_text(json.dumps(comparison, indent=2) + '\n')
    return comparison


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--splits', type=Path, default=Path('data/splits'))
    p.add_argument('--preset', type=Path, default=Path('config/presets/baseline_rbf_v1.json'))
    p.add_argument('--run-dir', type=Path, default=Path('artifacts/runs/optimized_run_001'))
    p.add_argument('--model-version', default='model_v2')
    p.add_argument('--folds', type=int, default=5)
    a = p.parse_args()
    print(json.dumps(optimize_candidate(a.splits, a.preset, a.run_dir, a.model_version, a.folds), indent=2))


if __name__ == '__main__':
    main()
