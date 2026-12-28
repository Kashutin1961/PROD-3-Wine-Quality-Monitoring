"""Integration tests with synthetic control and fake artifact bytes only."""
import hashlib
import json
from pathlib import Path
import pandas as pd
import pytest
from src.comparison_audit import build_audit, write_audit

POLICY = Path('config/policies/model_acceptance_v2.json')
Y = [0, 1, 0, 1]
BASE = [0, 0, 0, 1]
NEW = [0, 1, 0, 1]
GROUPS = ['g1', 'g2', 'g3', 'g4']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def manifests(tmp_path):
    control = tmp_path / 'control.csv'
    pd.DataFrame({'group_id': GROUPS, 'label': Y}).to_csv(control, index=False)
    train = tmp_path / 'train.txt'; train.write_text('train_1\ntrain_2\n')
    selection = tmp_path / 'selection.txt'; selection.write_text('select_1\nselect_2\n')
    e = dict(control_csv=str(control), control_sha256=digest(control),
             training_groups_file=str(train), training_groups_sha256=digest(train),
             selection_groups_file=str(selection), selection_groups_sha256=digest(selection),
             target_version='target_v1', feature_schema_version='wine_features_v1')
    for role in ('baseline', 'candidate'):
        folder = tmp_path / role; folder.mkdir()
        model = folder / 'model.joblib'; model.write_bytes(role.encode())
        meta = folder / 'training_metadata.json'
        meta.write_text(json.dumps(dict(model_version=role, status='candidate',
                                        model_artifact='model.joblib', model_artifact_sha256=digest(model),
                                        target_version='target_v1', feature_schema_version='wine_features_v1')))
        e[f'{role}_model'] = str(model)
        e[f'{role}_metadata'] = str(meta)
    pointer = tmp_path / 'active_model.json'
    pointer.write_text(json.dumps(dict(model_version='baseline', artifact_sha256=digest(Path(e['baseline_model'])))))
    e['active_pointer'] = str(pointer)
    c = dict(control_id='synthetic_control', control_sha256=e['control_sha256'],
             baseline_model_sha256=digest(Path(e['baseline_model'])),
             candidate_model_sha256=digest(Path(e['candidate_model'])),
             target_version='target_v1', baseline_target_version='target_v1', candidate_target_version='target_v1',
             feature_schema_version='wine_features_v1', baseline_feature_schema_version='wine_features_v1',
             candidate_feature_schema_version='wine_features_v1', approved_independent_control=True,
             no_group_leakage=True, same_control_rows=True, uncertainty_reviewed=True)
    return e, c


def audit(e, c):
    return build_audit(e, c, Y, BASE, NEW, GROUPS, POLICY, iterations=100, seed=7)


def test_all_checks_still_pending_attestation(manifests):
    result = audit(*manifests)
    assert result['status'] == 'pending_external_attestation'
    assert all(result['cross_checks'].values())
    assert result['promotion_performed'] is False
    assert result['external_attestation_complete'] is False


def test_control_hash_mismatch_rejected(manifests):
    e, c = manifests
    c['control_sha256'] = 'f' * 64
    result = audit(e, c)
    assert result['status'] == 'rejected'
    assert result['cross_checks']['control_sha256'] is False


def test_tampered_model_rejected(manifests):
    e, c = manifests
    with Path(e['candidate_model']).open('ab') as f:
        f.write(b'tampered')
    assert audit(e, c)['status'] == 'rejected'


def test_target_incompatibility_rejected(manifests):
    e, c = manifests
    c['candidate_target_version'] = 'target_v2'
    assert audit(e, c)['status'] == 'rejected'


def test_policy_failure_rejected(manifests):
    e, c = manifests
    c['uncertainty_reviewed'] = False
    assert audit(e, c)['status'] == 'rejected'


def test_write_once(manifests, tmp_path):
    report = audit(*manifests)
    path = tmp_path / 'audit.json'
    write_audit(report, path)
    assert json.loads(path.read_text())['promotion_performed'] is False
    with pytest.raises(FileExistsError):
        write_audit(report, path)


def test_prediction_rows_must_match_control(manifests):
    e, c = manifests
    control = pd.read_csv(e['control_csv'])
    control.loc[0, 'label'] = 1
    control.to_csv(e['control_csv'], index=False)
    e['control_sha256'] = digest(Path(e['control_csv']))
    c['control_sha256'] = e['control_sha256']
    result = audit(e, c)
    assert result['status'] == 'rejected'
    assert result['cross_checks']['control_rows_labels_groups'] is False
