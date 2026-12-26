import json
import numpy as np
import pandas as pd
import pytest
from src.validation import FEATURE_COLUMNS, LABEL_COLUMN
from src.training_strategies import build_model
from src.train import train_candidate
from src.evaluate import evaluate_candidate


PRESET = {
    'preset_id': 'baseline_rbf_v1', 'model_type': 'SVC',
    'preprocessing': {'scaler': 'StandardScaler'},
    'hyperparameters': {'kernel': 'rbf', 'C': 1.0, 'gamma': 0.1},
    'target': {'positive_class_threshold': 7}, 'training_strategy': 'batch'
}


def fixture_files(tmp_path):
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(60, 11)), columns=FEATURE_COLUMNS)
    y = pd.Series([0, 1] * 30, name=LABEL_COLUMN)
    split = tmp_path / 'splits'
    split.mkdir()
    X.iloc[:40].to_parquet(split / 'X_train.parquet')
    y.iloc[:40].to_frame().to_parquet(split / 'y_train.parquet')
    X.iloc[40:].to_parquet(split / 'X_test.parquet')
    y.iloc[40:].to_frame().to_parquet(split / 'y_test.parquet')
    (split / 'metadata.json').write_text(json.dumps({
        'dataset_version': 'dataset_v1', 'split_version': 'grouped_v1',
        'source_sha256': 'test-fixture', 'target_threshold': 7,
        'split_strategy': 'grouped', 'train_rows': 40, 'test_rows': 20,
        'train_positive': 20, 'test_positive': 10
    }))
    preset = tmp_path / 'preset.json'
    preset.write_text(json.dumps(PRESET))
    return split, preset


def test_strategy_builds_unfitted_pipeline():
    model = build_model(PRESET)
    assert list(model.named_steps) == ['scaler', 'classifier']
    assert model.named_steps['classifier'].kernel == 'rbf'


def test_unsupported_strategy_rejected():
    with pytest.raises(ValueError, match='batch'):
        build_model({**PRESET, 'training_strategy': 'incremental'})


def test_training_evaluation_artifacts(tmp_path):
    split, preset = fixture_files(tmp_path)
    run = tmp_path / 'run'
    meta = train_candidate(split, preset, run)
    assert meta['status'] == 'candidate'
    assert (run / 'model.joblib').exists()
    metrics = evaluate_candidate(split, run)
    assert 0 <= metrics['accuracy'] <= 1
    assert metrics['evaluation_rows'] == 20
    assert (run / 'evaluation_metrics.json').exists()
    with pytest.raises(FileExistsError):
        train_candidate(split, preset, run)


def test_preset_target_mismatch_rejected(tmp_path):
    split, preset = fixture_files(tmp_path)
    bad = {**PRESET, 'target': {'positive_class_threshold': 6}}
    preset.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match='threshold'):
        train_candidate(split, preset, tmp_path / 'run')


def test_artifact_tampering_rejected(tmp_path):
    split, preset = fixture_files(tmp_path)
    run = tmp_path / 'run'
    train_candidate(split, preset, run)
    with (run / 'model.joblib').open('ab') as f:
        f.write(b'tamper')
    with pytest.raises(ValueError, match='checksum'):
        evaluate_candidate(split, run)
