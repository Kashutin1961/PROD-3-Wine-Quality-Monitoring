import json
import numpy as np
import pandas as pd
import pytest
from src.compare_candidates import compare
from src.validation import FEATURE_COLUMNS, LABEL_COLUMN


def fixture(tmp_path):
    rng = np.random.default_rng(9)
    X = pd.DataFrame(rng.normal(size=(90, 11)), columns=FEATURE_COLUMNS)
    y = pd.Series([0, 1] * 45, name=LABEL_COLUMN)
    split = tmp_path / 'splits'; split.mkdir()
    X.to_parquet(split / 'X_train.parquet')
    y.to_frame().to_parquet(split / 'y_train.parquet')
    (split / 'metadata.json').write_text(json.dumps({
        'split_strategy': 'grouped', 'target_threshold': 7, 'train_rows': 90,
        'train_positive': 45, 'dataset_version': 'dataset_v1',
        'split_version': 'grouped_v1', 'source_sha256': 'fixture'}))
    preset = tmp_path / 'preset.json'
    preset.write_text(json.dumps({'preset_id': 'baseline_rbf_v1', 'training_strategy': 'batch',
        'model_type': 'SVC', 'preprocessing': {'scaler': 'StandardScaler'},
        'target': {'positive_class_threshold': 7},
        'hyperparameters': {'kernel': 'rbf', 'C': 1.0, 'gamma': 0.1}}))
    return split, preset


def test_nested_comparison_report(tmp_path):
    split, preset = fixture(tmp_path)
    out = tmp_path / 'report.json'
    report = compare(split, preset, out, outer_folds=3, inner_folds=2,
        grid={'classifier__C': [1.0], 'classifier__gamma': [0.1],
              'classifier__class_weight': [None, 'balanced']})
    assert report['promotion_performed'] is False
    assert len(report['folds']) == 3
    assert out.exists()
    assert set(report['pooled_out_of_fold']) == {'baseline', 'optimized_procedure'}
    with pytest.raises(FileExistsError):
        compare(split, preset, out, outer_folds=3, inner_folds=2)


def test_reject_non_grouped_split(tmp_path):
    split, preset = fixture(tmp_path)
    metadata = json.loads((split / 'metadata.json').read_text())
    metadata['split_strategy'] = 'historical'
    (split / 'metadata.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='grouped'):
        compare(split, preset, tmp_path / 'out.json')
