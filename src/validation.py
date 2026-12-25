"""Contracts for raw wine data, prepared features, labels and splits."""
import numpy as np
import pandas as pd

FEATURE_COLUMNS = (
    'fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
    'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density',
    'pH', 'sulphates', 'alcohol',
)
TARGET_COLUMN = 'quality'
LABEL_COLUMN = 'wine_class'


def _check_frame(frame: pd.DataFrame, columns: list[str]) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError('Expected pandas DataFrame')
    if frame.empty:
        raise ValueError('DataFrame is empty')
    if not frame.columns.is_unique:
        raise ValueError('Duplicate column names')
    if list(frame.columns) != columns:
        raise ValueError(f'Unexpected columns/order. Expected: {columns}')
    if not all(pd.api.types.is_numeric_dtype(frame[c]) and
               not pd.api.types.is_bool_dtype(frame[c]) for c in columns):
        raise ValueError('All features must be numeric (not boolean)')
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError('Missing or infinite values detected')


def validate_features(X: pd.DataFrame) -> None:
    _check_frame(X, list(FEATURE_COLUMNS))


def validate_raw_data(df: pd.DataFrame) -> None:
    _check_frame(df, [*FEATURE_COLUMNS, TARGET_COLUMN])
    quality = df[TARGET_COLUMN].to_numpy(dtype=float)
    if not np.all(quality == np.floor(quality)):
        raise ValueError('quality must contain integer scores')
    if not np.isin(quality, [3, 4, 5, 6, 7, 8]).all():
        raise ValueError('Unexpected quality score; expected values 3..8')


def validate_labels(y: pd.Series, expected_index=None) -> None:
    if not isinstance(y, pd.Series) or y.empty:
        raise ValueError('Labels must be a nonempty Series')
    if expected_index is not None and not y.index.equals(expected_index):
        raise ValueError('Feature and label indices are misaligned')
    if y.isna().any() or not y.isin([0, 1]).all():
        raise ValueError('Labels must contain only 0 or 1')


def validate_prepared_data(X: pd.DataFrame, y: pd.Series) -> None:
    validate_features(X)
    validate_labels(y, X.index)


def validate_split(X_train, X_test, y_train, y_test) -> None:
    validate_prepared_data(X_train, y_train)
    validate_prepared_data(X_test, y_test)
    if not X_train.index.is_unique or not X_test.index.is_unique:
        raise ValueError('Split indices must be unique')
    if not X_train.index.intersection(X_test.index).empty:
        raise ValueError('Train/test row identifiers overlap')
    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError('Both splits must contain both classes')
