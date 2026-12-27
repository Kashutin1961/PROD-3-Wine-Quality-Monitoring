import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from src.data_preparation import prepare_dataset, prepare_versioned_dataset
from src.dataset_registry import verify_dataset
from src.validation import FEATURE_COLUMNS


@pytest.fixture
def source(tmp_path):
    df = pd.DataFrame({c: [float(i + 1), float(i + 2), float(i + 3)]
                       for i, c in enumerate(FEATURE_COLUMNS)})
    df['quality'] = [5, 7, 8]
    csv = tmp_path / 'wine.csv'
    df.to_csv(csv, sep=';', index=False)
    target = tmp_path / 'target.json'
    target.write_text(json.dumps({
        'target_version': 'target_v1', 'source_column': 'quality', 'operator': '>=',
        'threshold': 7, 'positive_class': 1, 'negative_class': 0,
        'positive_label': 'good wine', 'negative_label': 'bad wine'}), encoding='utf-8')
    return csv, target, tmp_path


def test_legacy_output_unchanged(source):
    csv, _, root = source
    meta = prepare_dataset(csv, root / 'processed')
    assert meta['rows'] == 3 and meta['positive_count'] == 2
    assert 'metadata_schema_version' not in meta
    assert (root / 'processed/metadata.json').exists()
    assert not (root / 'history').exists()


def test_versioned_preparation_isolated_and_immutable(source):
    csv, target, root = source
    history = root / 'history'
    result = prepare_versioned_dataset(csv, 'dataset_v2', target, history)
    assert result['metadata_schema_version'] == 2
    assert result['positive_count'] == 2
    assert verify_dataset('dataset_v2', history) == result
    assert not (root / 'processed').exists()
    with pytest.raises(FileExistsError):
        prepare_versioned_dataset(csv, 'dataset_v2', target, history)


def test_invalid_target_does_not_publish(source):
    csv, target, root = source
    conf = json.loads(target.read_text())
    conf['threshold'] = 9
    target.write_text(json.dumps(conf))
    with pytest.raises(ValueError):
        prepare_versioned_dataset(csv, 'dataset_v2', target, root / 'history')
    assert not (root / 'history/dataset_v2').exists()


def test_cli_rejects_missing_target(source):
    csv, _, root = source
    result = subprocess.run([sys.executable, '-m', 'src.data_preparation',
                             '--input', str(csv), '--dataset-version', 'dataset_v2'],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert '--target-config' in result.stderr
    assert not (root / 'processed').exists()
