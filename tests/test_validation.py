import numpy as np
import pandas as pd
import pytest
from src.validation import FEATURE_COLUMNS, validate_raw_data, validate_prepared_data, validate_split


def raw():
    df = pd.DataFrame({name: [1.0, 2.0, 3.0, 4.0] for name in FEATURE_COLUMNS})
    df['quality'] = [5, 7, 6, 8]
    return df


def test_raw_valid():
    validate_raw_data(raw())


def test_wrong_order_rejected():
    df = raw()
    with pytest.raises(ValueError, match='columns/order'):
        validate_raw_data(df[list(reversed(df.columns))])


def test_missing_rejected():
    df = raw()
    df.loc[0, 'alcohol'] = np.nan
    with pytest.raises(ValueError, match='Missing'):
        validate_raw_data(df)


def test_invalid_quality_rejected():
    df = raw()
    df.loc[0, 'quality'] = 9
    with pytest.raises(ValueError, match='quality'):
        validate_raw_data(df)


def test_misaligned_labels_rejected():
    X = raw().drop(columns='quality')
    y = pd.Series([0, 1, 0, 1], index=[4, 5, 6, 7])
    with pytest.raises(ValueError, match='misaligned'):
        validate_prepared_data(X, y)


def test_overlapping_splits_rejected():
    X = raw().drop(columns='quality')
    y = pd.Series([0, 1, 0, 1])
    with pytest.raises(ValueError, match='overlap'):
        validate_split(X, X, y, y)
