import json

import pandas as pd
import pytest

from src.dataset_registry import register_dataset, verify_dataset
from src.validation import FEATURE_COLUMNS, LABEL_COLUMN


@pytest.fixture
def inputs(tmp_path):
    data = {name: [float(i + 1), float(i + 2), float(i + 3)] for i, name in enumerate(FEATURE_COLUMNS)}
    df = pd.DataFrame({**data, 'quality': [5, 7, 8]})
    raw = tmp_path / 'source.csv'
    features = tmp_path / 'features.parquet'
    labels = tmp_path / 'labels.parquet'
    df.to_csv(raw, sep=';', index=False)
    df[list(FEATURE_COLUMNS)].to_parquet(features)
    pd.DataFrame({LABEL_COLUMN: [0, 1, 1]}).to_parquet(labels)
    target = dict(target_version='target_v1', source_column='quality', operator='>=', threshold=7,
                  positive_class=1, negative_class=0, positive_label='good wine', negative_label='bad wine')
    return raw, features, labels, target, tmp_path / 'history'


def test_register_and_verify(inputs):
    raw, features, labels, target, root = inputs
    folder = register_dataset('dataset_v2', raw, features, labels, target, root)
    assert folder.name == 'dataset_v2'
    assert verify_dataset('dataset_v2', root)['positive_count'] == 2
    assert (folder / 'processed/features.parquet').exists()
    with pytest.raises(FileExistsError):
        register_dataset('dataset_v2', raw, features, labels, target, root)


def test_corruption_detected(inputs):
    raw, features, labels, target, root = inputs
    folder = register_dataset('dataset_v2', raw, features, labels, target, root)
    with (folder / 'raw/winequality-red.csv').open('ab') as out:
        out.write(b'corrupted')
    with pytest.raises(ValueError, match='целостность'):
        verify_dataset('dataset_v2', root)


def test_rejects_wrong_labels_without_publishing(inputs):
    raw, features, labels, target, root = inputs
    pd.DataFrame({LABEL_COLUMN: [1, 1, 1]}).to_parquet(labels)
    with pytest.raises(ValueError, match='Метки'):
        register_dataset('dataset_v2', raw, features, labels, target, root)
    assert not (root / 'dataset_v2').exists()


def test_rejects_invalid_version(inputs):
    raw, features, labels, target, root = inputs
    with pytest.raises(ValueError):
        register_dataset('../dataset_v2', raw, features, labels, target, root)
