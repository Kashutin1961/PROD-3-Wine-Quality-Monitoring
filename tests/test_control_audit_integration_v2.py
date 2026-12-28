"""Step 2.19: end-to-end contracts using synthetic data and fake model bytes.
No real registry, training, model loading, or promotion.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.validation import FEATURE_COLUMNS
from src.control_dataset import create_control_snapshot
from src.comparison_evidence import verify_evidence
from src.comparison_audit import build_audit

POLICY = Path('config/policies/model_acceptance_v2.json')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def integrated(tmp_path):
    columns = list(FEATURE_COLUMNS)
    rows = []
    for i in range(4):
        vals = [7.0 + .1*i, .5, .2, 2.0, .08, 12.0, 35.0, .996, 3.3, .65, 10.0]
        rows.append(dict(zip(columns, vals), label=i % 2, group_id=f'g{i}'))
    source = tmp_path / 'proposed.csv'
    pd.DataFrame(rows, columns=columns + ['label', 'group_id']).to_csv(source, index=False)
    train = tmp_path / 'training.txt'; train.write_text('train_1\ntrain_2\n', encoding='utf-8')
    selected = tmp_path / 'selection.txt'; selected.write_text('selected_1\n', encoding='utf-8')
    snap = tmp_path / 'control_snapshot'
    meta = create_control_snapshot(
        source, train, selected, snap, dataset_version='dataset_future',
        target_version='target_v1', feature_schema_version='wine_features_v1',
        split_version='independent_control_v1',
        source_description='Synthetic integration fixture only',
        acquired_at_utc='2026-12-27T12:00:00+00:00')
    evidence = dict(
        control_csv=str(snap / 'control.csv'), control_sha256=meta['control_sha256'],
        training_groups_file=str(snap / 'training_groups.txt'),
        training_groups_sha256=meta['training_groups_sha256'],
        selection_groups_file=str(snap / 'selection_groups.txt'),
        selection_groups_sha256=meta['selection_groups_sha256'],
        target_version=meta['target_version'],
        feature_schema_version=meta['feature_schema_version'])
    for role in ('baseline', 'candidate'):
        folder = tmp_path / role; folder.mkdir()
        model = folder / 'model.joblib'; model.write_bytes(role.encode())
        m = folder / 'training_metadata.json'
        m.write_text(json.dumps(dict(model_version=role, status='candidate',
            model_artifact='model.joblib', model_artifact_sha256=digest(model),
            target_version='target_v1', feature_schema_version='wine_features_v1')))
        evidence[f'{role}_model'] = str(model)
        evidence[f'{role}_metadata'] = str(m)
    pointer = tmp_path / 'active_model.json'
    pointer.write_text(json.dumps(dict(model_version='baseline',
        artifact_sha256=digest(evidence['baseline_model']))))
    evidence['active_pointer'] = str(pointer)
    comparison = dict(
        control_id='synthetic_snapshot', control_sha256=meta['control_sha256'],
        baseline_model_sha256=digest(evidence['baseline_model']),
        candidate_model_sha256=digest(evidence['candidate_model']),
        target_version='target_v1', baseline_target_version='target_v1',
        candidate_target_version='target_v1', feature_schema_version='wine_features_v1',
        baseline_feature_schema_version='wine_features_v1',
        candidate_feature_schema_version='wine_features_v1',
        approved_independent_control=True, no_group_leakage=True,
        same_control_rows=True, uncertainty_reviewed=True)
    return snap, meta, evidence, comparison, pointer


def audit(e, c):
    return build_audit(e, c, [0, 1, 0, 1], [0, 0, 0, 1], [0, 1, 0, 1],
                       ['g0', 'g1', 'g2', 'g3'], POLICY, iterations=100, seed=7)


def test_snapshot_to_evidence_to_audit(integrated):
    snap, meta, e, c, pointer = integrated
    before = pointer.read_bytes()
    verified = verify_evidence(e)
    assert verified['status'] == 'pending_external_attestation'
    result = audit(e, c)
    assert result['status'] == 'pending_external_attestation'
    assert all(result['cross_checks'].values())
    assert result['comparison']['rows'] == meta['rows']
    assert result['comparison']['groups'] == meta['groups']
    assert result['external_attestation_complete'] is False
    assert result['promotion_performed'] is False
    assert pointer.read_bytes() == before
    assert (snap / 'metadata.json').is_file()


def test_snapshot_tampering_rejected(integrated):
    snap, meta, e, c, _ = integrated
    with (snap / 'control.csv').open('a') as stream:
        stream.write('corrupt\n')
    assert audit(e, c)['status'] == 'rejected'


def test_snapshot_manifest_hash_mismatch_rejected(integrated):
    _, _, e, c, _ = integrated
    c['control_sha256'] = 'f' * 64
    result = audit(e, c)
    assert result['status'] == 'rejected'
    assert result['cross_checks']['control_sha256'] is False


def test_group_overlap_after_snapshot_rejected(integrated):
    snap, meta, e, c, _ = integrated
    groups = snap / 'training_groups.txt'
    groups.write_text('train_1\ng0\n', encoding='utf-8')
    e['training_groups_sha256'] = digest(groups)
    assert verify_evidence(e)['checks']['no_training_group_overlap'] is False
    assert audit(e, c)['status'] == 'rejected'


def test_target_mismatch_rejected(integrated):
    _, _, e, c, _ = integrated
    c['candidate_target_version'] = 'target_v2'
    assert audit(e, c)['status'] == 'rejected'
