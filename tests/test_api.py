import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.validation import FEATURE_COLUMNS
from api.main import app


def test_api_active_model_and_metrics(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(30, 11)), columns=FEATURE_COLUMNS)
    y = [0, 1] * 15
    model = Pipeline([('scaler', StandardScaler()), ('classifier', SVC(kernel='rbf'))]).fit(X, y)
    root = tmp_path / 'registry'
    folder = root / 'candidates' / 'model_v2'
    folder.mkdir(parents=True)
    joblib.dump(model, folder / 'model.joblib')
    checksum = hashlib.sha256((folder / 'model.joblib').read_bytes()).hexdigest()
    common = {'model_version': 'model_v2', 'preset_version': 'model_v2_optimized_preset',
              'dataset_version': 'dataset_v1', 'split_version': 'grouped_v1'}
    (root / 'active_model.json').write_text(json.dumps({**common, 'artifact_sha256': checksum}))
    (folder / 'training_metadata.json').write_text(json.dumps({**common,
        'model_artifact': 'model.joblib', 'model_artifact_sha256': checksum, 'status': 'candidate'}))
    (folder / 'evaluation_metrics.json').write_text(json.dumps({**common,
        'status': 'candidate_evaluated', 'accuracy': 0.76, 'precision': 0.35,
        'recall': 0.86, 'f1_score': 0.50}))
    monkeypatch.setenv('WINE_MODEL_REGISTRY', str(root))
    with TestClient(app) as client:
        assert client.get('/health').json()['model_version'] == 'model_v2'
        response = client.post('/predict', json=X.iloc[0].to_dict())
        assert response.status_code == 200
        assert response.json()['prediction'] in (0, 1)
        assert response.json()['model_version'] == 'model_v2'
        bad = client.post('/predict', json={'alcohol': 9.4})
        assert bad.status_code == 422
        text = client.get('/metrics').text
        assert 'wine_model_evaluation_score{metric="f1_score"} 0.5' in text
        assert 'wine_prediction_requests_total{result="success"}' in text
        assert 'wine_model_info' in text
