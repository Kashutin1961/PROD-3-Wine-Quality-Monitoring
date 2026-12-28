"""Regression tests for historical active model and invalid registry states."""
import hashlib
import json

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from api.main import app, load_active_model
from src.validation import FEATURE_COLUMNS


def _write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


@pytest.fixture
def registry(tmp_path):
    root = tmp_path / 'registry'
    candidate = root / 'candidates' / 'model_v2'
    candidate.mkdir(parents=True)
    X = pd.DataFrame([[float(i + 1) for i in range(11)],
                      [float(i + 2) for i in range(11)]], columns=FEATURE_COLUMNS)
    model = DummyClassifier(strategy='constant', constant=1).fit(X, [0, 1])
    model_path = candidate / 'model.joblib'
    joblib.dump(model, model_path)
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    metadata = dict(model_version='model_v2', preset_version='model_v2_optimized_preset',
                    dataset_version='dataset_v1', split_version='grouped_v1',
                    model_artifact='model.joblib', model_artifact_sha256=digest, status='candidate')
    evaluation = dict(model_version='model_v2', preset_version='model_v2_optimized_preset',
                      dataset_version='dataset_v1', split_version='grouped_v1',
                      status='candidate_evaluated', accuracy=.8, precision=.7, recall=.6, f1_score=.65)
    pointer = dict(model_version='model_v2', preset_version='model_v2_optimized_preset',
                   dataset_version='dataset_v1', split_version='grouped_v1', artifact_sha256=digest)
    _write(candidate / 'training_metadata.json', metadata)
    _write(candidate / 'evaluation_metrics.json', evaluation)
    _write(root / 'active_model.json', pointer)
    return root


def test_legacy_active_model_without_schema_version(registry):
    model, pointer, evaluation = load_active_model(registry)
    assert pointer['model_version'] == 'model_v2'
    assert evaluation['status'] == 'candidate_evaluated'
    assert hasattr(model, 'predict')


def test_tampered_model_rejected(registry):
    with (registry / 'candidates/model_v2/model.joblib').open('ab') as f:
        f.write(b'tamper')
    with pytest.raises(ValueError, match='checksum'):
        load_active_model(registry)


def test_unapproved_candidate_rejected(registry):
    path = registry / 'candidates/model_v2/evaluation_metrics.json'
    obj = json.loads(path.read_text())
    obj['status'] = 'screening_only'
    _write(path, obj)
    with pytest.raises(ValueError, match='not trained and evaluated'):
        load_active_model(registry)


def test_inconsistent_metadata_rejected(registry):
    path = registry / 'candidates/model_v2/training_metadata.json'
    obj = json.loads(path.read_text())
    obj['dataset_version'] = 'dataset_v2'
    _write(path, obj)
    with pytest.raises(ValueError, match='disagreement'):
        load_active_model(registry)


def test_health_predict_metrics_with_legacy_model(registry, monkeypatch):
    monkeypatch.setenv('WINE_MODEL_REGISTRY', str(registry))
    payload = {name: float(i + 1) for i, name in enumerate(FEATURE_COLUMNS)}
    with TestClient(app) as client:
        assert client.get('/health').json() == {'status': 'ok', 'model_version': 'model_v2'}
        response = client.post('/predict', json=payload)
        assert response.status_code == 200
        assert response.json()['prediction'] == 1
        metrics = client.get('/metrics')
        assert metrics.status_code == 200
        assert 'wine_model_ready' in metrics.text
        assert 'wine_prediction_requests_total' in metrics.text
