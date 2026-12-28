import hashlib
import json
import pytest
from src.model_registry import register_candidate, get_active, promote_model, rollback_model, bootstrap_model


def candidate(tmp_path, model_id='model_v1'):
    run = tmp_path / 'run'
    run.mkdir()
    payload = b'test artifact bytes; never deserialize this fixture'
    (run / 'model.joblib').write_bytes(payload)
    meta = {
        'model_version': model_id, 'preset_version': 'baseline_rbf_v1',
        'dataset_version': 'dataset_v1', 'split_version': 'grouped_v1',
        'model_artifact': 'model.joblib', 'model_artifact_sha256': hashlib.sha256(payload).hexdigest(),
        'status': 'candidate'
    }
    metrics = {
        'model_version': model_id, 'preset_version': 'baseline_rbf_v1',
        'dataset_version': 'dataset_v1', 'split_version': 'grouped_v1',
        'accuracy': 0.9, 'precision': 0.8, 'recall': 0.3, 'f1_score': 0.44,
        'status': 'candidate_evaluated'
    }
    (run / 'training_metadata.json').write_text(json.dumps(meta))
    (run / 'evaluation_metrics.json').write_text(json.dumps(metrics))
    return run


def test_register_and_manual_promotion(tmp_path):
    run = candidate(tmp_path)
    registry = tmp_path / 'registry'
    result = register_candidate(run, registry)
    assert result['model_version'] == 'model_v1'
    assert get_active(registry) is None
    with pytest.raises(PermissionError):
        promote_model('model_v1', 'Initial baseline approval', registry)
    with pytest.raises(PermissionError, match='use bootstrap'):
        promote_model('model_v1', 'Initial baseline approval', registry, approve=True)
    active = bootstrap_model('model_v1', 'Initial baseline approval', registry, approve=True)
    assert active['preset_version'] == 'baseline_rbf_v1'
    assert get_active(registry)['model_version'] == 'model_v1'
    assert len((registry / 'model_history.jsonl').read_text().splitlines()) == 2


def test_duplicate_registration_rejected(tmp_path):
    run = candidate(tmp_path)
    registry = tmp_path / 'registry'
    register_candidate(run, registry)
    with pytest.raises(FileExistsError):
        register_candidate(run, registry)


def test_corrupted_model_rejected(tmp_path):
    run = candidate(tmp_path)
    (run / 'model.joblib').write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        register_candidate(run, tmp_path / 'registry')


def test_inconsistent_metrics_rejected(tmp_path):
    run = candidate(tmp_path)
    path = run / 'evaluation_metrics.json'
    metrics = json.loads(path.read_text())
    metrics['dataset_version'] = 'dataset_v2'
    path.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match='disagreement'):
        register_candidate(run, tmp_path / 'registry')


def test_rollback_requires_approval(tmp_path):
    run = candidate(tmp_path)
    registry = tmp_path / 'registry'
    register_candidate(run, registry)
    with pytest.raises(PermissionError):
        rollback_model('model_v1', 'Return to baseline', registry)
