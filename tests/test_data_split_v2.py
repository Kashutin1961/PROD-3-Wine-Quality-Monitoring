import json
import pandas as pd
import pytest
from src.data_preparation import prepare_versioned_dataset
from src.data_split import split_versioned_dataset, verify_versioned_split
from src.validation import FEATURE_COLUMNS

@pytest.fixture
def registered(tmp_path):
    # Several unique groups with both classes, sufficient for five folds.
    n = 60
    df = pd.DataFrame({c: [float(i + j / 100) for j in range(n)] for i, c in enumerate(FEATURE_COLUMNS)})
    df['quality'] = [7 if j % 4 == 0 else 5 for j in range(n)]
    raw = tmp_path / 'raw.csv'
    df.to_csv(raw, sep=';', index=False)
    target = tmp_path / 'target.json'
    target.write_text(json.dumps({'target_version':'target_v1','source_column':'quality',
      'operator':'>=','threshold':7,'positive_class':1,'negative_class':0,
      'positive_label':'good wine','negative_label':'bad wine'}))
    root = tmp_path / 'history'
    prepare_versioned_dataset(raw, 'dataset_v2', target, root)
    return root

def test_split_registration_and_duplicate_rejection(registered):
    meta = split_versioned_dataset('dataset_v2', 'grouped_v2', registered)
    assert meta['train_rows'] + meta['test_rows'] == 60
    assert verify_versioned_split('dataset_v2', 'grouped_v2', registered) == meta
    with pytest.raises(FileExistsError):
        split_versioned_dataset('dataset_v2', 'grouped_v2', registered)

def test_split_corruption(registered):
    split_versioned_dataset('dataset_v2', 'grouped_v2', registered)
    p = registered / 'dataset_v2/splits/grouped_v2/X_test.parquet'
    with p.open('ab') as f:
        f.write(b'corrupt')
    with pytest.raises(ValueError, match='Контрольная сумма'):
        verify_versioned_split('dataset_v2', 'grouped_v2', registered)

def test_rejects_invalid_split_id(registered):
    with pytest.raises(ValueError):
        split_versioned_dataset('dataset_v2', '../grouped_v2', registered)
