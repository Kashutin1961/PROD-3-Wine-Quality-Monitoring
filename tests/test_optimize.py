import json
import numpy as np
import pandas as pd
import pytest
from src.validation import FEATURE_COLUMNS, LABEL_COLUMN
from src.optimize import optimize_candidate
from src.training_strategies import build_model


def test_optimized_preset_supports_class_weight():
    preset = {'training_strategy': 'batch', 'model_type': 'SVC',
              'preprocessing': {'scaler': 'StandardScaler'},
              'hyperparameters': {'kernel': 'rbf', 'C': 1.0, 'gamma': 0.1, 'class_weight': 'balanced'}}
    assert build_model(preset).named_steps['classifier'].class_weight == 'balanced'


def test_optimize_only_uses_training_and_saves_screening(tmp_path, monkeypatch):
    import src.optimize as opt
    monkeypatch.setattr(opt, 'SEARCH_GRID', {
        'classifier__C': [1.0], 'classifier__gamma': [0.1],
        'classifier__class_weight': [None, 'balanced']})
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(60, 11)), columns=FEATURE_COLUMNS)
    y = pd.Series([0, 1] * 30, name=LABEL_COLUMN)
    split = tmp_path / 'splits'; split.mkdir()
    X.to_parquet(split / 'X_train.parquet')
    y.to_frame().to_parquet(split / 'y_train.parquet')
    (split / 'metadata.json').write_text(json.dumps({
        'split_strategy': 'grouped', 'target_threshold': 7, 'train_rows': 60,
        'train_positive': 30, 'dataset_version': 'dataset_v1',
        'split_version': 'grouped_v1', 'source_sha256': 'fixture'}))
    preset = tmp_path / 'preset.json'
    preset.write_text(json.dumps({'preset_id': 'baseline_rbf_v1', 'training_strategy': 'batch',
        'model_type': 'SVC', 'preprocessing': {'scaler': 'StandardScaler'},
        'target': {'positive_class_threshold': 7},
        'hyperparameters': {'kernel': 'rbf', 'C': 1.0, 'gamma': 0.1}}))
    out = tmp_path / 'candidate'
    result = optimize_candidate(split, preset, out, folds=3)
    assert result['status'] == 'screening_only'
    assert (out / 'model.joblib').is_file()
    assert (out / 'candidate_preset.json').is_file()
    with pytest.raises(FileExistsError):
        optimize_candidate(split, preset, out, folds=3)
