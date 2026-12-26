"""FastAPI prediction service with Prometheus metrics for the active wine model.

Run from project root: uvicorn api.main:app --host 127.0.0.1 --port 8000
"""
import hashlib
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST

from src.validation import FEATURE_COLUMNS, validate_features

REGISTRY_ENV = 'WINE_MODEL_REGISTRY'

REQUESTS = Counter('wine_prediction_requests_total', 'Prediction requests', ['result'])
LATENCY = Histogram('wine_prediction_latency_seconds', 'Prediction latency in seconds')
MODEL_QUALITY = Gauge('wine_model_evaluation_score', 'Held-out evaluation score, not live production performance', ['metric'])
MODEL_INFO = Gauge('wine_model_info', 'Active model identity', ['model_version', 'preset_version', 'dataset_version'])
MODEL_READY = Gauge('wine_model_ready', 'Whether an active model loaded successfully')


class WineFeatures(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra='forbid')
    fixed_acidity: float = Field(alias='fixed acidity', allow_inf_nan=False)
    volatile_acidity: float = Field(alias='volatile acidity', allow_inf_nan=False)
    citric_acid: float = Field(alias='citric acid', allow_inf_nan=False)
    residual_sugar: float = Field(alias='residual sugar', allow_inf_nan=False)
    chlorides: float = Field(allow_inf_nan=False)
    free_sulfur_dioxide: float = Field(alias='free sulfur dioxide', allow_inf_nan=False)
    total_sulfur_dioxide: float = Field(alias='total sulfur dioxide', allow_inf_nan=False)
    density: float = Field(allow_inf_nan=False)
    pH: float = Field(allow_inf_nan=False)
    sulphates: float = Field(allow_inf_nan=False)
    alcohol: float = Field(allow_inf_nan=False)

    def as_frame(self):
        values = self.model_dump(by_alias=True)
        frame = pd.DataFrame([[values[name] for name in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
        validate_features(frame)
        return frame


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_active_model(root: Path):
    root = Path(root)
    pointer_path = root / 'active_model.json'
    pointer = json.loads(pointer_path.read_text(encoding='utf-8'))
    model_id = pointer['model_version']
    if not isinstance(model_id, str) or not model_id.replace('_', '').replace('-', '').isalnum():
        raise ValueError('Invalid active model identifier')
    folder = root / 'candidates' / model_id
    meta = json.loads((folder / 'training_metadata.json').read_text(encoding='utf-8'))
    evaluation = json.loads((folder / 'evaluation_metrics.json').read_text(encoding='utf-8'))
    for field in ('model_version', 'preset_version', 'dataset_version', 'split_version'):
        if meta[field] != evaluation[field] or pointer[field] != meta[field]:
            raise ValueError(f'Inconsistent model metadata: {field}')
    if meta.get('model_artifact') != 'model.joblib' or evaluation.get('status') != 'candidate_evaluated':
        raise ValueError('Active candidate is not fully evaluated')
    path = folder / 'model.joblib'
    checksum = sha256_file(path)
    if checksum != meta['model_artifact_sha256'] or checksum != pointer['artifact_sha256']:
        raise ValueError('Model checksum mismatch')
    # joblib uses pickle; only load locally generated, trusted registry artifacts.
    model = joblib.load(path)
    if not hasattr(model, 'predict'):
        raise ValueError('Registered artifact cannot predict')
    return model, pointer, evaluation


@asynccontextmanager
async def lifespan(app: FastAPI):
    root = Path(os.environ.get(REGISTRY_ENV, 'artifacts/registry'))
    MODEL_READY.set(0)
    model, pointer, evaluation = load_active_model(root)
    app.state.model = model
    app.state.pointer = pointer
    for name in ('accuracy', 'precision', 'recall', 'f1_score'):
        MODEL_QUALITY.labels(metric=name).set(float(evaluation[name]))
    MODEL_INFO.clear()
    MODEL_INFO.labels(model_version=pointer['model_version'], preset_version=pointer['preset_version'],
                      dataset_version=pointer['dataset_version']).set(1)
    MODEL_READY.set(1)
    yield
    MODEL_READY.set(0)


app = FastAPI(title='Wine Quality Model Monitoring', version='0.1.0', lifespan=lifespan)


@app.get('/health')
def health(request: Request):
    return {'status': 'ok', 'model_version': request.app.state.pointer['model_version']}


@app.post('/predict')
def predict(wine: WineFeatures, request: Request):
    started = time.perf_counter()
    try:
        prediction = int(request.app.state.model.predict(wine.as_frame())[0])
        if prediction not in (0, 1):
            raise ValueError('Unexpected prediction class')
        REQUESTS.labels(result='success').inc()
        return {'prediction': prediction, 'label': 'good wine' if prediction else 'bad wine',
                'model_version': request.app.state.pointer['model_version']}
    except Exception as exc:
        REQUESTS.labels(result='error').inc()
        raise HTTPException(status_code=500, detail='Prediction failed') from exc
    finally:
        LATENCY.observe(time.perf_counter() - started)


@app.get('/metrics', include_in_schema=False)
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
