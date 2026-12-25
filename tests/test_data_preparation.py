import json
import pandas as pd
from src.validation import FEATURE_COLUMNS, LABEL_COLUMN
from src.data_preparation import prepare_dataset
from src.data_split import split_dataset


def test_end_to_end_data_stages(tmp_path):
    # Synthetic fixture only for tests; not used as model evaluation data.
    raw = pd.DataFrame({name: [float(i % 5 + 1) for i in range(40)] for name in FEATURE_COLUMNS})
    raw['quality'] = [5, 7] * 20
    csv = tmp_path / 'raw.csv'
    raw.to_csv(csv, sep=';', index=False)
    prepared, splits = tmp_path / 'prepared', tmp_path / 'splits'
    meta = prepare_dataset(csv, prepared)
    assert meta['positive_count'] == 20
    split_meta = split_dataset(prepared, splits)
    assert split_meta['train_rows'] == 32
    assert split_meta['test_rows'] == 8
    X_train = pd.read_parquet(splits / 'X_train.parquet')
    X_test = pd.read_parquet(splits / 'X_test.parquet')
    assert X_train.index.intersection(X_test.index).empty
    assert pd.read_parquet(splits / 'y_train.parquet')[LABEL_COLUMN].isin([0, 1]).all()
    assert json.loads((splits / 'metadata.json').read_text())['target_threshold'] == 7


def test_grouped_split_keeps_identical_features_together(tmp_path):
    # Repeated features with conflicting labels must still stay in one partition.
    raw = pd.DataFrame({name: [float(i // 2) for i in range(80)] for name in FEATURE_COLUMNS})
    raw['quality'] = [5, 7] * 40
    csv = tmp_path / 'duplicates.csv'
    raw.to_csv(csv, sep=';', index=False)
    prepared, splits = tmp_path / 'prepared', tmp_path / 'splits'
    prepare_dataset(csv, prepared)
    meta = split_dataset(prepared, splits, strategy='grouped')
    a = pd.read_parquet(splits / 'X_train.parquet')
    b = pd.read_parquet(splits / 'X_test.parquet')
    assert pd.MultiIndex.from_frame(a).intersection(pd.MultiIndex.from_frame(b)).empty
    assert meta['split_strategy'] == 'grouped'


def test_historical_mode_is_available(tmp_path):
    raw = pd.DataFrame({name: [float(i) for i in range(40)] for name in FEATURE_COLUMNS})
    raw['quality'] = [5, 7] * 20
    csv = tmp_path / 'raw.csv'
    raw.to_csv(csv, sep=';', index=False)
    prepare_dataset(csv, tmp_path / 'prepared')
    meta = split_dataset(tmp_path / 'prepared', tmp_path / 'splits', strategy='historical')
    assert meta['split_strategy'] == 'historical'
    assert meta['test_rows'] == 8
