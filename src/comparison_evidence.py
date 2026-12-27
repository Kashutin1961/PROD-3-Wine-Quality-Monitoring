"""Read-only, fail-closed evidence checks. No joblib deserialization or promotion.

This verifies supplied local artifacts and group exclusion, not the historical
claim that a control set was never seen during model selection.
"""
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

_SHA = re.compile(r'^[0-9a-f]{64}$')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _check_digest(path, expected):
    return (isinstance(expected, str) and _SHA.fullmatch(expected) is not None
            and Path(path).is_file() and sha256(path) == expected)


def verify_evidence(manifest):
    """Return detailed checks; never assert independently verified selection history.

    Paths are supplied by the caller. Do not process untrusted files.
    Control CSV requires `group_id` and `label` columns; training/selection
    group files are newline-delimited group IDs.
    """
    if not isinstance(manifest, dict):
        raise ValueError('Evidence manifest must be an object')
    required = ('control_csv', 'control_sha256', 'training_groups_file',
                'training_groups_sha256', 'selection_groups_file',
                'selection_groups_sha256', 'baseline_model', 'baseline_metadata',
                'candidate_model', 'candidate_metadata', 'active_pointer',
                'target_version', 'feature_schema_version')
    missing = [k for k in required if k not in manifest]
    if missing:
        raise ValueError('Missing manifest fields: ' + ', '.join(missing))
    checks = {}
    reasons = []

    def record(name, ok, reason):
        checks[name] = bool(ok)
        if not ok:
            reasons.append(reason)

    for prefix, filekey, hashkey in (
        ('control_integrity', 'control_csv', 'control_sha256'),
        ('training_groups_integrity', 'training_groups_file', 'training_groups_sha256'),
        ('selection_groups_integrity', 'selection_groups_file', 'selection_groups_sha256'),
    ):
        record(prefix, _check_digest(manifest[filekey], manifest[hashkey]),
               f'Checksum mismatch or missing file: {filekey}')

    for role in ('baseline', 'candidate'):
        path = Path(manifest[f'{role}_model'])
        meta_path = Path(manifest[f'{role}_metadata'])
        try:
            meta = _json(meta_path)
            record(f'{role}_artifact', meta.get('model_artifact') == 'model.joblib'
                   and path.name == 'model.joblib'
                   and _check_digest(path, meta.get('model_artifact_sha256')),
                   f'{role} artifact identity/checksum mismatch')
            record(f'{role}_status', meta.get('status') == 'candidate',
                   f'{role} is not a trained candidate')
            record(f'{role}_schema', meta.get('target_version', manifest['target_version']) == manifest['target_version']
                   and meta.get('feature_schema_version', manifest['feature_schema_version']) == manifest['feature_schema_version'],
                   f'{role} target/feature schema mismatch')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            record(f'{role}_artifact', False, f'{role} metadata unavailable: {exc}')
            record(f'{role}_status', False, f'{role} status unknown')
            record(f'{role}_schema', False, f'{role} schema unknown')

    try:
        active = _json(manifest['active_pointer'])
        baseline_meta = _json(manifest['baseline_metadata'])
        record('active_identity', active.get('model_version') == baseline_meta.get('model_version')
               and active.get('artifact_sha256') == baseline_meta.get('model_artifact_sha256'),
               'Baseline is not the active registry model')
    except (OSError, ValueError, TypeError):
        record('active_identity', False, 'Active pointer cannot be verified')

    if all(checks.get(k, False) for k in ('control_integrity', 'training_groups_integrity', 'selection_groups_integrity')):
        try:
            control = pd.read_csv(manifest['control_csv'])
            if not {'group_id', 'label'}.issubset(control.columns) or control.empty:
                raise ValueError('Control requires group_id and label')
            if control[['group_id', 'label']].isna().any().any() or not control['label'].isin([0, 1]).all():
                raise ValueError('Invalid control labels/groups')
            if control['group_id'].astype(str).str.strip().eq('').any():
                raise ValueError('Empty group IDs')
            groups = set(control['group_id'].astype(str))
            def read_groups(name):
                lines = Path(manifest[name]).read_text(encoding='utf-8').splitlines()
                if not lines or any(not x.strip() for x in lines):
                    raise ValueError('Empty or invalid group list')
                return set(lines)
            train = read_groups('training_groups_file')
            selection = read_groups('selection_groups_file')
            record('no_training_group_overlap', groups.isdisjoint(train), 'Control overlaps training groups')
            record('no_selection_group_overlap', groups.isdisjoint(selection), 'Control overlaps selection groups')
            record('control_has_two_groups', len(groups) >= 2, 'Control requires at least two groups')
        except (OSError, ValueError, TypeError, pd.errors.ParserError) as exc:
            record('no_training_group_overlap', False, f'Control group check failed: {exc}')
            record('no_selection_group_overlap', False, 'Selection group check failed')
            record('control_has_two_groups', False, 'Control group count unknown')
    else:
        for k in ('no_training_group_overlap', 'no_selection_group_overlap', 'control_has_two_groups'):
            record(k, False, 'Group integrity checks failed')

    passed = all(checks.values())
    return {
        'status': 'pending_external_attestation' if passed else 'rejected',
        'checks': checks, 'reasons': reasons,
        'selection_history_independently_verified': False,
        'promotion_performed': False,
    }
