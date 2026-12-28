"""Shared preflight for trusted local wine classifiers (joblib is pickle-based)."""
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.validation import FEATURE_COLUMNS, validate_features

# One representative, valid API request; not a quality/evaluation dataset.
SMOKE_SAMPLE = dict(zip(FEATURE_COLUMNS, (7.4, .7, 0., 1.9, .076, 11., 34.,
                                         .9978, 3.51, .56, 9.4)))


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_model_contract(meta):
    """Legacy snapshots without version fields retain documented target_v1."""
    if meta.get('metadata_schema_version') == 2:
        if meta.get('target_version') != 'target_v1':
            raise ValueError('Incompatible API target version')
        if meta.get('feature_schema_version') != 'wine_features_v1':
            raise ValueError('Incompatible API feature schema')
    else:
        if meta.get('target_version', 'target_v1') != 'target_v1':
            raise ValueError('Incompatible API target version')
        if meta.get('feature_schema_version', 'wine_features_v1') != 'wine_features_v1':
            raise ValueError('Incompatible API feature schema')


def predict_binary(model, frame):
    validate_features(frame)
    raw = np.asarray(model.predict(frame))
    if raw.shape != (len(frame),) or raw.dtype.kind not in 'biuf' or not np.isin(raw, [0, 1]).all():
        raise ValueError('Unexpected prediction class or shape')
    return raw.astype(int)


def load_candidate_model(path, meta):
    """Verify hash before deserialization, then check named inputs and binary output.

    A matching digest does not establish trust. Only load artifacts produced
    by the trusted local project pipeline.
    """
    validate_model_contract(meta)
    if sha256_file(path) != meta['model_artifact_sha256']:
        raise ValueError('Model artifact checksum mismatch')
    try:
        model = joblib.load(path)
    except Exception as exc:
        raise ValueError('Registered model cannot be loaded') from exc
    if not callable(getattr(model, 'predict', None)):
        raise ValueError('Registered artifact cannot predict')
    names = getattr(model, 'feature_names_in_', None)
    if names is None or list(names) != list(FEATURE_COLUMNS):
        raise ValueError('Model feature names/order incompatible with API')
    if getattr(model, 'n_features_in_', None) != len(FEATURE_COLUMNS):
        raise ValueError('Model feature count incompatible with API')
    classes = np.asarray(getattr(model, 'classes_', []))
    if classes.shape != (2,) or classes.dtype.kind not in 'biuf' or set(classes.tolist()) != {0, 1}:
        raise ValueError('Model classes incompatible with binary API')
    try:
        predict_binary(model, pd.DataFrame([SMOKE_SAMPLE], columns=FEATURE_COLUMNS))
    except Exception as exc:
        raise ValueError('Model prediction preflight failed') from exc
    return model
