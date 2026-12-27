"""Only temporary files and synthetic data; no real registry modifications."""
import hashlib
import json
import pandas as pd
import pytest
from src.comparison_evidence import verify_evidence


def _hash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def evidence(tmp_path):
    root = tmp_path
    control = root / 'control.csv'
    pd.DataFrame({'group_id': ['c1', 'c2'], 'label': [0, 1]}).to_csv(control, index=False)
    train = root / 'train.txt'; train.write_text('t1\nt2\n')
    selection = root / 'selection.txt'; selection.write_text('s1\ns2\n')
    out = dict(control_csv=str(control), control_sha256=_hash(control),
               training_groups_file=str(train), training_groups_sha256=_hash(train),
               selection_groups_file=str(selection), selection_groups_sha256=_hash(selection),
               target_version='target_v1', feature_schema_version='wine_features_v1')
    for role in ('baseline', 'candidate'):
        folder = root / role; folder.mkdir()
        model = folder / 'model.joblib'; model.write_bytes(b'trusted-fixture-' + role.encode())
        meta = folder / 'training_metadata.json'
        meta.write_text(json.dumps({'model_version': role, 'status': 'candidate',
                                    'model_artifact': 'model.joblib',
                                    'model_artifact_sha256': _hash(model),
                                    'target_version': 'target_v1',
                                    'feature_schema_version': 'wine_features_v1'}))
        out[f'{role}_model'] = str(model)
        out[f'{role}_metadata'] = str(meta)
    pointer = root / 'active_model.json'
    pointer.write_text(json.dumps({'model_version': 'baseline',
                                   'artifact_sha256': _hash(root / 'baseline/model.joblib')}))
    out['active_pointer'] = str(pointer)
    return out


def test_valid_files_still_need_external_attestation(evidence):
    result = verify_evidence(evidence)
    assert all(result['checks'].values())
    assert result['status'] == 'pending_external_attestation'
    assert result['selection_history_independently_verified'] is False
    assert result['promotion_performed'] is False


def test_tampered_control_rejected(evidence):
    with open(evidence['control_csv'], 'a') as f:
        f.write('c3,1\n')
    assert verify_evidence(evidence)['status'] == 'rejected'


def test_training_overlap_rejected(evidence):
    path = evidence['training_groups_file']
    with open(path, 'a') as f:
        f.write('c1\n')
    evidence['training_groups_sha256'] = _hash(__import__('pathlib').Path(path))
    assert verify_evidence(evidence)['checks']['no_training_group_overlap'] is False


def test_selection_overlap_rejected(evidence):
    path = evidence['selection_groups_file']
    with open(path, 'a') as f:
        f.write('c2\n')
    evidence['selection_groups_sha256'] = _hash(__import__('pathlib').Path(path))
    assert verify_evidence(evidence)['checks']['no_selection_group_overlap'] is False


def test_tampered_model_rejected(evidence):
    with open(evidence['candidate_model'], 'ab') as f:
        f.write(b'changed')
    assert verify_evidence(evidence)['checks']['candidate_artifact'] is False


def test_active_pointer_mismatch_rejected(evidence):
    pointer = evidence['active_pointer']
    with open(pointer, 'w') as f:
        json.dump({'model_version': 'other', 'artifact_sha256': 'x'}, f)
    assert verify_evidence(evidence)['checks']['active_identity'] is False


def test_schema_mismatch_rejected(evidence):
    evidence['feature_schema_version'] = 'incompatible'
    assert verify_evidence(evidence)['status'] == 'rejected'


def test_missing_manifest_field_rejected(evidence):
    del evidence['control_sha256']
    with pytest.raises(ValueError, match='Missing manifest'):
        verify_evidence(evidence)
