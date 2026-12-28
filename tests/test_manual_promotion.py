"""Isolated registry tests: real locally trained classifiers, synthetic quality evidence."""
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from fastapi.testclient import TestClient

from api.main import app
from src.comparison_audit import build_audit, write_audit
from src.model_loading import SMOKE_SAMPLE
from src.model_registry import bootstrap_model, get_active, promote_model, register_candidate, rollback_model
from src.promotion_policy import DEFAULT_POLICY
from src.validation import FEATURE_COLUMNS

REASON = 'Operator accepts documented model quality risk'
METRICS = dict(accuracy=.8, precision=.7, recall=.6, f1_score=.65)


def write(path, obj):
    path.write_text(json.dumps(obj), encoding='utf-8')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register(root, model_id, *, schema=2, columns=FEATURE_COLUMNS, target='target_v1',
             model_bytes=None, constant=1, classes=(0, 1)):
    source = root.parent / (model_id + '_source')
    source.mkdir()
    model = source / 'model.joblib'
    if model_bytes is None:
        X = pd.DataFrame([[1.] * len(columns), [2.] * len(columns)], columns=columns)
        joblib.dump(DummyClassifier(strategy='constant', constant=constant).fit(X, list(classes)), model)
    else:
        model.write_bytes(model_bytes)
    meta = dict(model_version=model_id, preset_version='test_preset', dataset_version='dataset_v1',
                split_version='grouped_v1', model_artifact='model.joblib', model_artifact_sha256=digest(model),
                status='candidate')
    if schema == 2:
        meta.update(metadata_schema_version=2, target_version=target, feature_schema_version='wine_features_v1',
                    preset_sha256='a'*64, split_artifacts_sha256={'X_test.parquet': 'b'*64})
    evaluation = {**meta, **METRICS, 'status': 'candidate_evaluated'}
    if schema == 2:
        raw = source / 'source_evaluation_metrics.json'
        write(raw, evaluation)
        evaluation.update(registration_review_required=True, promotion_performed=False,
                          evaluation_source='v2_existing_held_out_grouped_test', evaluation_metrics_sha256=digest(raw))
    write(source / 'training_metadata.json', meta)
    write(source / 'evaluation_metrics.json', evaluation)
    register_candidate(source, root)
    return meta


@pytest.fixture
def registry(tmp_path):
    root = tmp_path / 'registry'
    register(root, 'model_v1', schema=None, constant=0)
    register(root, 'model_v2')
    bootstrap_model('model_v1', REASON, root, approve=True)
    return root


def history(root):
    return [json.loads(line) for line in (root / 'model_history.jsonl').read_text().splitlines()]


def test_forced_promotion_and_rollback(registry):
    before = get_active(registry)
    with pytest.raises(PermissionError, match='--force'):
        promote_model('model_v2', REASON, registry, approve=True)
    assert get_active(registry) == before
    activated = promote_model('model_v2', REASON, registry, approve=True, force=True, operator='operator1')
    assert activated['approval_type'] == 'manual_override'
    assert not activated['quality_policy_passed']
    assert get_active(registry) == activated
    event = history(registry)[-1]
    assert event['event'] == 'model_promoted'
    assert event['previous_model_version'] == 'model_v1' and event['operator'] == 'operator1'
    assert event['warnings'] and event['technical_checks_passed']
    assert history(registry)[-2]['transition_id'] == event['transition_id']
    result = rollback_model('model_v1', REASON, registry, approve=True, force=True)
    assert result['model_version'] == 'model_v1'
    assert history(registry)[-1]['event'] == 'model_rollback'


@pytest.mark.parametrize('kwargs,match', [
    ({'model_bytes': b'invalid-pickle'}, 'cannot be loaded'),
    ({'columns': tuple(reversed(FEATURE_COLUMNS))}, 'feature names/order'),
    ({'target': 'target_v2'}, 'target version'),
    ({'classes': (0, 2), 'constant': 2}, 'binary API'),
])
def test_technical_failure_cannot_be_forced(registry, kwargs, match):
    register(registry, 'model_v3', **kwargs)
    before = (registry / 'active_model.json').read_bytes()
    old_history = history(registry)
    with pytest.raises(ValueError, match=match):
        promote_model('model_v3', REASON, registry, approve=True, force=True)
    assert (registry / 'active_model.json').read_bytes() == before
    assert history(registry) == old_history


def test_checksum_and_snapshot_tamper(registry):
    path = registry / 'candidates/model_v2/evaluation_metrics.json'
    orig = path.read_bytes()
    evaluation = json.loads(orig)
    evaluation['recall'] = .99
    write(path, evaluation)
    with pytest.raises(ValueError, match='snapshot disagreement'):
        promote_model('model_v2', REASON, registry, approve=True, force=True)
    path.write_bytes(orig)
    with (path.parent / 'model.joblib').open('ab') as f:
        f.write(b'tampered')
    with pytest.raises(ValueError, match='checksum'):
        promote_model('model_v2', REASON, registry, approve=True, force=True)
    assert get_active(registry)['model_version'] == 'model_v1'


def test_force_does_not_skip_approval_reason_or_registration(registry):
    with pytest.raises(PermissionError, match='--approve'):
        promote_model('model_v2', REASON, registry, force=True)
    with pytest.raises(ValueError, match='meaningful'):
        promote_model('model_v2', 'short', registry, approve=True, force=True)
    with pytest.raises(FileNotFoundError):
        promote_model('model_v9', REASON, registry, approve=True, force=True)
    with pytest.raises(ValueError, match='previously active'):
        rollback_model('model_v2', REASON, registry, approve=True, force=True)


def make_evidence(root, tmp_path, *, poor=False):
    groups = ['g1', 'g2', 'g3', 'g4']
    labels = [0, 1, 0, 1]
    control = tmp_path / 'control.csv'
    pd.DataFrame({'group_id': groups, 'label': labels}).to_csv(control, index=False)
    train = tmp_path / 'train.txt'; train.write_text('train_1\n')
    selection = tmp_path / 'selection.txt'; selection.write_text('selection_1\n')
    e = dict(control_csv=str(control), control_sha256=digest(control), training_groups_file=str(train),
             training_groups_sha256=digest(train), selection_groups_file=str(selection),
             selection_groups_sha256=digest(selection), target_version='target_v1',
             feature_schema_version='wine_features_v1', active_pointer=str(root / 'active_model.json'))
    for role, model_id in [('baseline','model_v1'), ('candidate','model_v2')]:
        directory = root / 'candidates' / model_id
        e[role + '_model'] = str(directory / 'model.joblib')
        e[role + '_metadata'] = str(directory / 'training_metadata.json')
    c = dict(control_id='test_control', control_sha256=e['control_sha256'],
             baseline_model_sha256=digest(Path(e['baseline_model'])),
             candidate_model_sha256=digest(Path(e['candidate_model'])),
             target_version='target_v1', feature_schema_version='wine_features_v1',
             baseline_target_version='target_v1', candidate_target_version='target_v1',
             baseline_feature_schema_version='wine_features_v1', candidate_feature_schema_version='wine_features_v1',
             approved_independent_control=True, no_group_leakage=True, same_control_rows=True,
             uncertainty_reviewed=True)
    audit = build_audit(e, c, labels, [0,0,0,1], [0,0,0,1] if poor else labels, groups, DEFAULT_POLICY, iterations=100)
    report = tmp_path / 'audit.json'; write_audit(audit, report)
    att = dict(attestation_schema_version=1, comparison_report_sha256=digest(report),
               policy_sha256=digest(DEFAULT_POLICY), control_sha256=c['control_sha256'],
               baseline_model_version='model_v1', baseline_model_sha256=c['baseline_model_sha256'],
               candidate_model_version='model_v2', candidate_model_sha256=c['candidate_model_sha256'],
               target_version='target_v1', feature_schema_version='wine_features_v1',
               independence_confirmed=True, uncertainty_reviewed=True,
               reviewer='synthetic-test-reviewer', reason='Synthetic test fixture only')
    attestation = tmp_path / 'attestation.json'; write(attestation, att)
    return report, attestation


def test_policy_passed_with_attestation(registry, tmp_path):
    report, att = make_evidence(registry, tmp_path)
    result = promote_model('model_v2', REASON, registry, approve=True, comparison_report=report, attestation=att)
    assert result['quality_policy_passed'] and not result['force']
    event = history(registry)[-1]
    assert event['policy_sha256'] == digest(DEFAULT_POLICY)
    assert event['comparison_report_sha256'] == digest(report)
    assert event['attested_by'] == 'synthetic-test-reviewer'


@pytest.mark.parametrize('field', ['baseline_model_sha256', 'policy_sha256', 'control_sha256',
                                  'comparison_report_sha256'])
def test_invalid_attestation_requires_force(registry, tmp_path, field):
    report, att = make_evidence(registry, tmp_path)
    obj = json.loads(att.read_text()); obj[field] = '0'*64; write(att, obj)
    with pytest.raises(PermissionError, match='--force'):
        promote_model('model_v2', REASON, registry, approve=True, comparison_report=report, attestation=att)
    assert get_active(registry)['model_version'] == 'model_v1'


def test_failed_comparable_quality_requires_force(registry, tmp_path):
    report, att = make_evidence(registry, tmp_path, poor=True)
    with pytest.raises(PermissionError, match='--force'):
        promote_model('model_v2', REASON, registry, approve=True, comparison_report=report, attestation=att)
    promote_model('model_v2', REASON, registry, approve=True, force=True, comparison_report=report, attestation=att)
    assert history(registry)[-1]['checks']['f1_improved'] is False


def test_pointer_failure_records_failure(registry, monkeypatch):
    old = (registry / 'active_model.json').read_bytes()
    def fail(*args):
        raise OSError('simulated pointer update failure')
    monkeypatch.setattr('src.model_registry._atomic_json', fail)
    with pytest.raises(OSError):
        promote_model('model_v2', REASON, registry, approve=True, force=True)
    assert (registry / 'active_model.json').read_bytes() == old
    assert history(registry)[-1]['event'] == 'model_transition_failed'


def test_api_after_promotion(registry, monkeypatch):
    promote_model('model_v2', REASON, registry, approve=True, force=True)
    monkeypatch.setenv('WINE_MODEL_REGISTRY', str(registry))
    with TestClient(app) as client:
        assert client.get('/health').json()['model_version'] == 'model_v2'
        prediction = client.post('/predict', json=SMOKE_SAMPLE)
        assert prediction.status_code == 200
        assert prediction.json()['prediction'] == 1
        assert 'model_version="model_v2"' in client.get('/metrics').text
    rollback_model('model_v1', REASON, registry, approve=True, force=True)
    with TestClient(app) as client:
        assert client.get('/health').json()['model_version'] == 'model_v1'
        assert client.post('/predict', json=SMOKE_SAMPLE).json()['prediction'] == 0
