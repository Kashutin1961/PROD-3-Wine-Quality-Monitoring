"""Nested grouped CV: compare fixed RBF baseline with the optimization procedure.

This module never reads the held-out test split and never promotes a model.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.util import hash_pandas_object
from sklearn.base import clone
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from src.training_strategies import build_model
from src.optimize import SEARCH_GRID
from src.validation import LABEL_COLUMN, validate_prepared_data

POLICY_KEYS = {"policy_id", "primary_metric", "min_f1_gain", "min_recall",
               "min_precision", "require_manual_approval", "evaluation_protocol"}
PROTOCOL_KEYS = {"method", "outer_folds", "inner_folds", "random_state"}


def validate_acceptance_policy(policy):
    if not isinstance(policy, dict) or set(policy) != POLICY_KEYS:
        raise ValueError("Missing or unexpected acceptance policy fields")
    if not isinstance(policy["policy_id"], str) or not policy["policy_id"].strip():
        raise ValueError("Invalid policy_id")
    if policy["primary_metric"] != "f1_score":
        raise ValueError("Unsupported primary metric")
    for key in ("min_f1_gain", "min_recall", "min_precision"):
        value = policy[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f"Invalid threshold: {key}")
    if policy["require_manual_approval"] is not True:
        raise ValueError("Manual approval must be required")
    protocol = policy["evaluation_protocol"]
    if not isinstance(protocol, dict) or set(protocol) != PROTOCOL_KEYS:
        raise ValueError("Invalid evaluation protocol fields")
    if protocol["method"] != "nested_grouped_cv":
        raise ValueError("Unsupported evaluation protocol")
    for key in ("outer_folds", "inner_folds"):
        if type(protocol[key]) is not int or protocol[key] < 2:
            raise ValueError(f"Invalid {key}")
    if type(protocol["random_state"]) is not int or protocol["random_state"] < 0:
        raise ValueError("Invalid random_state")
    return policy


def load_acceptance_policy(path="config/candidate_acceptance.json"):
    with Path(path).open(encoding="utf-8") as stream:
        return validate_acceptance_policy(json.load(stream))


def scores(y_true, y_pred):
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1_score': float(f1_score(y_true, y_pred, zero_division=0)),
    }


def _folds(X, y, n_splits, seed):
    if n_splits < 2:
        raise ValueError('At least two folds required')
    groups = hash_pandas_object(X, index=False)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    result = list(cv.split(X, y, groups))
    for tr, va in result:
        if y.iloc[tr].nunique() != 2 or y.iloc[va].nunique() != 2:
            raise ValueError('Each CV training and validation fold must contain both classes')
        if set(groups.iloc[tr]).intersection(set(groups.iloc[va])):
            raise ValueError('Feature groups overlap across CV folds')
    return result


def compare(split_dir, preset_path, output_path, outer_folds=None, inner_folds=None,
            seed=None, policy=None, grid=None):
    split_dir, preset_path, output_path = map(Path, (split_dir, preset_path, output_path))
    if output_path.exists():
        raise FileExistsError(f'Comparison report already exists: {output_path}')
    split_meta = json.loads((split_dir / 'metadata.json').read_text(encoding='utf-8'))
    preset = json.loads(preset_path.read_text(encoding='utf-8'))
    if split_meta.get('split_strategy') != 'grouped':
        raise ValueError('Comparison requires grouped split')
    if split_meta.get('target_threshold') != preset['target']['positive_class_threshold']:
        raise ValueError('Target threshold mismatch')
    X = pd.read_parquet(split_dir / 'X_train.parquet')
    y = pd.read_parquet(split_dir / 'y_train.parquet')[LABEL_COLUMN]
    validate_prepared_data(X, y)
    if len(X) != split_meta['train_rows'] or int(y.sum()) != split_meta['train_positive']:
        raise ValueError('Train data does not match metadata')
    grid = SEARCH_GRID if grid is None else grid
    policy = validate_acceptance_policy(load_acceptance_policy() if policy is None else policy)
    protocol = policy['evaluation_protocol']
    if outer_folds is None:
        outer_folds = protocol['outer_folds']
    if inner_folds is None:
        inner_folds = protocol['inner_folds']
    if seed is None:
        seed = protocol['random_state']
    outer = _folds(X, y, outer_folds, seed)
    base_oof = np.empty(len(y), dtype=int)
    candidate_oof = np.empty(len(y), dtype=int)
    fold_results = []
    for fold, (tr, va) in enumerate(outer, 1):
        Xtr, Xva, ytr, yva = X.iloc[tr], X.iloc[va], y.iloc[tr], y.iloc[va]
        base = build_model(preset)
        base.fit(Xtr, ytr)
        bp = base.predict(Xva)
        inner = _folds(Xtr, ytr, inner_folds, seed + fold)
        search = GridSearchCV(build_model(preset), grid, scoring='f1',
                              cv=inner, n_jobs=1, refit=True, error_score='raise')
        search.fit(Xtr, ytr)
        cp = search.predict(Xva)
        base_oof[va], candidate_oof[va] = bp, cp
        fold_results.append({
            'fold': fold, 'train_rows': len(tr), 'validation_rows': len(va),
            'baseline': scores(yva, bp), 'optimized': scores(yva, cp),
            'selected_params': search.best_params_,
            'inner_best_f1': float(search.best_score_),
        })
    baseline = scores(y, base_oof)
    optimized = scores(y, candidate_oof)
    fold_summary = {}
    for name in ('baseline', 'optimized'):
        fold_summary[name] = {
            metric: {'mean': float(np.mean([f[name][metric] for f in fold_results])),
                     'std': float(np.std([f[name][metric] for f in fold_results], ddof=1))}
            for metric in ('accuracy', 'precision', 'recall', 'f1_score')
        }
    gain = optimized['f1_score'] - baseline['f1_score']
    passed = (gain >= policy['min_f1_gain'] and
              optimized['recall'] >= policy['min_recall'] and
              optimized['precision'] >= policy['min_precision'])
    report = {
        'report_type': 'nested_grouped_cv_strategy_comparison',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'dataset_version': split_meta['dataset_version'],
        'split_version': split_meta['split_version'],
        'source_sha256': split_meta['source_sha256'],
        'baseline_preset': preset['preset_id'],
        'optimized_run_reference': 'model_v2 (screening only; not independently evaluated here)',
        'outer_folds': outer_folds, 'inner_folds': inner_folds, 'seed': seed,
        'search_grid': grid, 'acceptance_policy_id': policy['policy_id'],
        'acceptance_policy': policy,
        'pooled_out_of_fold': {'baseline': baseline, 'optimized_procedure': optimized},
        'fold_summary': fold_summary, 'folds': fold_results,
        'f1_gain': float(gain),
        'recommendation': 'eligible_for_manual_review' if passed else 'retain_baseline_for_now',
        'promotion_performed': False,
        'interpretation': 'Compares fixed baseline strategy vs nested optimization procedure on training data only. Does not validate the saved model_v2 artifact or justify automatic promotion.'
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--splits', type=Path, default=Path('data/splits'))
    parser.add_argument('--preset', type=Path, default=Path('config/presets/baseline_rbf_v1.json'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/comparisons/comparison_001.json'))
    parser.add_argument('--outer-folds', type=int, default=None)
    parser.add_argument('--inner-folds', type=int, default=None)
    parser.add_argument('--policy', type=Path, default=Path('config/candidate_acceptance.json'))
    args = parser.parse_args()
    result = compare(args.splits, args.preset, args.output, args.outer_folds, args.inner_folds,
                     policy=load_acceptance_policy(args.policy))
    print(json.dumps({'recommendation': result['recommendation'],
                      'pooled_out_of_fold': result['pooled_out_of_fold'],
                      'f1_gain': result['f1_gain'], 'report': str(args.output)}, indent=2))


if __name__ == '__main__':
    main()
