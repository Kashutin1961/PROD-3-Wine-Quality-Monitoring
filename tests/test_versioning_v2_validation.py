"""Проверки контрактов v2; исторические функции не заменяются."""
import copy
import json
from pathlib import Path
import pytest
from src.validation import FEATURE_COLUMNS, validate_target_config, validate_dataset_metadata, validate_split_metadata


def test_target_v1_config():
    target = json.loads(Path('config/targets/target_v1.json').read_text(encoding='utf-8'))
    assert validate_target_config(target) == target
    for change in ({'threshold': True}, {'threshold': 9}, {'operator': '<='}, {'positive_class': 0}):
        invalid = {**target, **change}
        with pytest.raises(ValueError):
            validate_target_config(invalid)


def dataset():
    return {'metadata_schema_version': 2, 'dataset_version': 'dataset_v2',
            'target_version': 'target_v1', 'feature_schema_version': 'wine_features_v1',
            'source_sha256': 'a' * 64, 'feature_columns': list(FEATURE_COLUMNS),
            'rows': 100, 'positive_count': 20, 'duplicate_rows_in_raw': 5,
            'target_threshold': 7}


def test_dataset_metadata_contract():
    assert validate_dataset_metadata(dataset())
    for change in ({'metadata_schema_version': 1}, {'source_sha256': 'wrong'},
                   {'feature_columns': list(reversed(FEATURE_COLUMNS))}, {'rows': 0},
                   {'positive_count': 101}, {'target_threshold': 7.5}):
        with pytest.raises(ValueError):
            validate_dataset_metadata({**dataset(), **change})


def test_split_metadata_contract():
    d = dataset()
    s = {'metadata_schema_version': 2, 'dataset_version': d['dataset_version'],
         'target_version': d['target_version'], 'feature_schema_version': d['feature_schema_version'],
         'source_sha256': d['source_sha256'], 'target_threshold': d['target_threshold'],
         'split_version': 'grouped_v2', 'split_strategy': 'grouped', 'test_size': 0.2,
         'random_state': 42, 'train_rows': 80, 'test_rows': 20,
         'train_positive': 16, 'test_positive': 4}
    assert validate_split_metadata(s, d)
    for change in ({'dataset_version': 'dataset_v3'}, {'target_version': 'target_v2'},
                   {'train_rows': 79}, {'test_positive': 0}, {'test_size': float('nan')},
                   {'split_strategy': 'historical'}):
        with pytest.raises(ValueError):
            validate_split_metadata({**s, **change}, d)
