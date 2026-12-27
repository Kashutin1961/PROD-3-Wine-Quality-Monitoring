"""Prepare a read-only review snapshot of a proposed independent control CSV.

No data collection, training, model loading, registry writes or promotion.
Input must be a trusted CSV with the 11 wine features, label and group_id.
"""
import hashlib
import json
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from src.validation import FEATURE_COLUMNS, validate_features

_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _groups(path):
    p = Path(path)
    values = p.read_text(encoding='utf-8').splitlines()
    if not values or any(not v or v != v.strip() for v in values) or len(values) != len(set(values)):
        raise ValueError('Group list must contain unique nonblank identifiers')
    return set(values)


def inspect_control(source_csv, training_groups, selection_groups, *,
                    dataset_version, target_version, feature_schema_version, split_version,
                    source_description, acquired_at_utc):
    """Validate proposed control and return a metadata draft, not attestation."""
    for name, value in (('dataset_version', dataset_version), ('target_version', target_version),
                        ('feature_schema_version', feature_schema_version), ('split_version', split_version)):
        if not isinstance(value, str) or not _ID.fullmatch(value):
            raise ValueError(f'Invalid {name}')
    if not isinstance(source_description, str) or len(source_description.strip()) < 12:
        raise ValueError('A meaningful source description is required')
    try:
        from datetime import datetime
        dt = datetime.fromisoformat(acquired_at_utc.replace('Z', '+00:00'))
        if dt.tzinfo is None:
            raise ValueError('Timezone required')
    except (AttributeError, ValueError) as exc:
        raise ValueError('acquired_at_utc must be timezone-aware ISO 8601') from exc
    source = Path(source_csv)
    frame = pd.read_csv(source)
    expected = list(FEATURE_COLUMNS) + ['label', 'group_id']
    if list(frame.columns) != expected or frame.empty:
        raise ValueError('Control CSV must contain 11 ordered features, label, group_id')
    validate_features(frame[list(FEATURE_COLUMNS)])
    if frame[['label', 'group_id']].isna().any().any() or not frame['label'].isin([0, 1]).all():
        raise ValueError('Invalid labels or groups')
    if not all(type(x) is str and x and x == x.strip() for x in frame['group_id']):
        raise ValueError('Invalid group identifiers')
    group_ids = set(frame['group_id'])
    if len(group_ids) < 2:
        raise ValueError('At least two groups required')
    # Equal feature rows must belong to the same group; group assignment must
    # be stable and not mix labels. This is a necessary, not sufficient, check.
    features = frame[list(FEATURE_COLUMNS)]
    key = features.apply(lambda row: json.dumps([float(x) for x in row], separators=(',', ':')), axis=1)
    if pd.DataFrame({'key': key, 'group': frame['group_id']}).groupby('key')['group'].nunique().max() != 1:
        raise ValueError('Identical features assigned to different groups')
    if frame.groupby('group_id')['label'].nunique().max() != 1:
        raise ValueError('Conflicting labels within a group')
    train, selected = _groups(training_groups), _groups(selection_groups)
    if not group_ids.isdisjoint(train) or not group_ids.isdisjoint(selected):
        raise ValueError('Control groups overlap training or selection groups')
    return {
        'schema': 'control_dataset_snapshot_v2', 'dataset_version': dataset_version,
        'target_version': target_version, 'feature_schema_version': feature_schema_version,
        'split_version': split_version, 'source_description': source_description.strip(),
        'acquired_at_utc': acquired_at_utc, 'rows': len(frame),
        'positive_rows': int(frame['label'].sum()), 'groups': len(group_ids),
        'control_sha256': sha256(source),
        'training_groups_sha256': sha256(training_groups),
        'selection_groups_sha256': sha256(selection_groups),
        'independence_attested': False, 'status': 'pending_external_attestation',
        'promotion_performed': False,
    }


def create_control_snapshot(source_csv, training_groups, selection_groups, output_dir, **metadata):
    """Create a separate write-once snapshot; never overwrite an existing path."""
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(f'Snapshot already exists: {output}')
    info = inspect_control(source_csv, training_groups, selection_groups, **metadata)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.control-', dir=output.parent))
    try:
        for source, name in ((source_csv, 'control.csv'), (training_groups, 'training_groups.txt'),
                             (selection_groups, 'selection_groups.txt')):
            shutil.copy2(source, staging / name)
        for name, expected in (('control.csv', info['control_sha256']),
                               ('training_groups.txt', info['training_groups_sha256']),
                               ('selection_groups.txt', info['selection_groups_sha256'])):
            if sha256(staging / name) != expected:
                raise ValueError('Source changed during snapshot: ' + name)
        info['created_at_utc'] = datetime.now(timezone.utc).isoformat()
        (staging / 'metadata.json').write_text(json.dumps(info, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        attestation = {'control_sha256': info['control_sha256'], 'reviewer': None,
                       'reviewed_at_utc': None, 'source_verified': False,
                       'full_training_selection_history_reviewed': False,
                       'independence_approved': False, 'rationale': None}
        (staging / 'attestation_template.json').write_text(
            json.dumps(attestation, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        if output.exists():
            raise FileExistsError(f'Snapshot already exists: {output}')
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return info
