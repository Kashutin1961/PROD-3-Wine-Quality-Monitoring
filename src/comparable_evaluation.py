"""Paired evaluation on a separately approved control set. No registry mutation.

Only load trusted project-generated joblib artifacts. Control data provenance
must be verified by a human before setting approved_independent_control=True.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from src.acceptance_policy import evaluate_acceptability, load_policy

METRICS = ('accuracy', 'precision', 'recall', 'f1_score')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _scores(y, pred):
    return {
        'accuracy': float(accuracy_score(y, pred)),
        'precision': float(precision_score(y, pred, zero_division=0)),
        'recall': float(recall_score(y, pred, zero_division=0)),
        'f1_score': float(f1_score(y, pred, zero_division=0)),
    }


def _binary(values, name):
    a = np.asarray(values)
    if a.ndim != 1 or len(a) == 0 or not np.isin(a, [0, 1]).all():
        raise ValueError(f'{name} must be nonempty binary vector')
    return a.astype(int)


def paired_group_bootstrap(y, baseline_pred, candidate_pred, groups, *, iterations=1000, seed=42):
    """Percentile 95% intervals for candidate minus baseline; resample groups."""
    if not isinstance(iterations, int) or isinstance(iterations, bool) or iterations < 100:
        raise ValueError('iterations must be >=100')
    y, b, c = (_binary(x, name) for x, name in ((y, 'y'), (baseline_pred, 'baseline'), (candidate_pred, 'candidate')))
    g = np.asarray(groups)
    if g.ndim != 1 or len(g) != len(y) or len(b) != len(y) or len(c) != len(y) or pd.isna(g).any():
        raise ValueError('Lengths/groups mismatch')
    unique, inverse = np.unique(g.astype(str), return_inverse=True)
    if len(unique) < 2:
        raise ValueError('At least two groups required')
    rng = np.random.default_rng(seed)
    samples = {metric: [] for metric in METRICS}
    indices = [np.flatnonzero(inverse == k) for k in range(len(unique))]
    for _ in range(iterations):
        chosen = rng.integers(len(unique), size=len(unique))
        idx = np.concatenate([indices[i] for i in chosen])
        sb, sc = _scores(y[idx], b[idx]), _scores(y[idx], c[idx])
        for metric in METRICS:
            samples[metric].append(sc[metric] - sb[metric])
    return {k: {'low': float(np.quantile(v, .025)), 'high': float(np.quantile(v, .975))}
            for k, v in samples.items()}


def compare_predictions(y, baseline_pred, candidate_pred, groups, manifest, policy,
                        *, iterations=1000, seed=42):
    """Compare frozen predictions. Caller must verify manifest provenance externally."""
    y, b, c = (_binary(x, name) for x, name in ((y, 'y'), (baseline_pred, 'baseline'), (candidate_pred, 'candidate')))
    if len(y) != len(b) or len(y) != len(c) or len(groups) != len(y):
        raise ValueError('Length mismatch')
    if not isinstance(manifest, dict):
        raise ValueError('Missing control manifest')
    required = ('control_id', 'control_sha256', 'baseline_model_sha256', 'candidate_model_sha256',
                'target_version', 'feature_schema_version', 'baseline_target_version',
                'candidate_target_version', 'baseline_feature_schema_version',
                'candidate_feature_schema_version', 'approved_independent_control',
                'no_group_leakage', 'same_control_rows', 'uncertainty_reviewed')
    if any(k not in manifest for k in required):
        raise ValueError('Incomplete control manifest')
    for key in ('control_sha256', 'baseline_model_sha256', 'candidate_model_sha256'):
        value = manifest[key]
        if not isinstance(value, str) or len(value) != 64 or any(ch not in '0123456789abcdef' for ch in value):
            raise ValueError(f'Invalid {key}')
    if not isinstance(manifest['control_id'], str) or not manifest['control_id'].strip():
        raise ValueError('Missing control ID')
    for key in ('approved_independent_control', 'no_group_leakage', 'same_control_rows', 'uncertainty_reviewed'):
        if type(manifest[key]) is not bool:
            raise ValueError(f'Invalid evidence {key}')
    compatible_target = (manifest['target_version'] == manifest['baseline_target_version'] == manifest['candidate_target_version'])
    compatible_features = (manifest['feature_schema_version'] == manifest['baseline_feature_schema_version'] == manifest['candidate_feature_schema_version'])
    baseline, candidate = _scores(y, b), _scores(y, c)
    evidence = {
        'same_control_dataset': manifest['same_control_rows'],
        'independent_grouped_holdout': manifest['approved_independent_control'] and manifest['no_group_leakage'],
        'compatible_target': compatible_target,
        'compatible_feature_schema': compatible_features,
        'uncertainty_reviewed': manifest['uncertainty_reviewed'],
    }
    intervals = paired_group_bootstrap(y, b, c, groups, iterations=iterations, seed=seed)
    result = evaluate_acceptability(policy, baseline, candidate, evidence)
    # Manifest assertions are not independently verified here. Never grant eligibility.
    if result['status'] == 'eligible_for_manual_review':
        result['status'] = 'pending_evidence_verification'
    return {
        'report_type': 'paired_independent_grouped_control_v2',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'control_manifest': manifest,
        'rows': len(y), 'groups': len(set(map(str, groups))), 'positive_rows': int(y.sum()),
        'baseline': {**baseline, 'confusion_matrix_0_1': confusion_matrix(y, b, labels=[0, 1]).tolist()},
        'candidate': {**candidate, 'confusion_matrix_0_1': confusion_matrix(y, c, labels=[0, 1]).tolist()},
        'delta_candidate_minus_baseline': {k: candidate[k] - baseline[k] for k in METRICS},
        'paired_group_bootstrap_95pct': intervals,
        'policy_result': result,
        'evidence_verified_by_software': False,
        'promotion_performed': False,
    }


def write_report(report, output):
    """Write once, no overwrite; does not update registry."""
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write('\n')
    return path
