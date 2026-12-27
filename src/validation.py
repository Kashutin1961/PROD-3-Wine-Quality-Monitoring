"""Контракты исходных данных, признаков, меток и разбиений."""
import math
import re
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

# Контракты схемы v2. Старые функции выше оставлены без изменения поведения.
_VERSION = re.compile(r'^[A-Za-z][A-Za-z0-9_.-]{0,79}$')
_SHA256 = re.compile(r'^[0-9a-f]{64}$')


def _version(value, field):
    if not isinstance(value, str) or not _VERSION.fullmatch(value):
        raise ValueError(f'Некорректный идентификатор {field}')
    return value


def _sha256(value, field):
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f'Некорректная контрольная сумма {field}')
    return value


def validate_target_config(config: dict) -> dict:
    """Проверить версионированное определение бинарной цели (пока только >=)."""
    if not isinstance(config, dict):
        raise TypeError('Конфигурация цели должна быть словарём')
    required = {'target_version', 'source_column', 'operator', 'threshold',
                'positive_class', 'negative_class', 'positive_label', 'negative_label'}
    if set(config) != required:
        raise ValueError('Неверный состав полей конфигурации цели')
    _version(config['target_version'], 'target_version')
    if config['source_column'] != TARGET_COLUMN or config['operator'] != '>=':
        raise ValueError('Поддерживается только quality >= threshold')
    threshold = config['threshold']
    if type(threshold) is not int or not 3 <= threshold <= 8:
        raise ValueError('Порог должен быть целым числом от 3 до 8')
    if type(config['positive_class']) is not int or config['positive_class'] != 1:
        raise ValueError('Положительный класс должен быть 1')
    if type(config['negative_class']) is not int or config['negative_class'] != 0:
        raise ValueError('Отрицательный класс должен быть 0')
    for field in ('positive_label', 'negative_label'):
        if not isinstance(config[field], str) or not config[field].strip():
            raise ValueError(f'Пустая метка: {field}')
    return config


def validate_dataset_metadata(meta: dict) -> dict:
    """Проверить метаданные нового набора данных без чтения файлов.

    Исторические метаданные без metadata_schema_version обрабатываются
    прежними скриптами, но не принимаются за v2 автоматически.
    """
    if not isinstance(meta, dict) or type(meta.get('metadata_schema_version')) is not int or meta['metadata_schema_version'] != 2:
        raise ValueError('Ожидается metadata_schema_version = 2')
    for field in ('dataset_version', 'target_version', 'feature_schema_version'):
        _version(meta.get(field), field)
    _sha256(meta.get('source_sha256'), 'source_sha256')
    if meta.get('feature_schema_version') != 'wine_features_v1' or meta.get('feature_columns') != list(FEATURE_COLUMNS):
        raise ValueError('Несовместимая схема признаков')
    for field in ('rows', 'positive_count', 'duplicate_rows_in_raw'):
        if type(meta.get(field)) is not int or meta[field] < 0:
            raise ValueError(f'Некорректное количество: {field}')
    if meta['rows'] == 0 or meta['positive_count'] > meta['rows'] or meta['duplicate_rows_in_raw'] >= meta['rows']:
        raise ValueError('Несогласованные количества наблюдений')
    if type(meta.get('target_threshold')) is not int or not 3 <= meta['target_threshold'] <= 8:
        raise ValueError('Некорректный порог')
    return meta


def validate_split_metadata(meta: dict, dataset_meta: dict) -> dict:
    """Проверить связь разбиения v2 с метаданными датасета v2."""
    validate_dataset_metadata(dataset_meta)
    if not isinstance(meta, dict) or type(meta.get('metadata_schema_version')) is not int or meta['metadata_schema_version'] != 2:
        raise ValueError('Ожидается метаданные разбиения схемы 2')
    _version(meta.get('split_version'), 'split_version')
    for field in ('dataset_version', 'target_version', 'feature_schema_version', 'source_sha256', 'target_threshold'):
        if meta.get(field) != dataset_meta[field]:
            raise ValueError(f'Несовпадение разбиения и данных: {field}')
    if meta.get('split_strategy') != 'grouped':
        raise ValueError('Для новых экспериментов требуется grouped')
    size = meta.get('test_size')
    if isinstance(size, bool) or not isinstance(size, (float, int)) or not math.isfinite(size) or not 0 < size < 1:
        raise ValueError('Некорректная доля теста')
    if type(meta.get('random_state')) is not int or meta['random_state'] < 0:
        raise ValueError('Некорректный random_state')
    for field in ('train_rows', 'test_rows', 'train_positive', 'test_positive'):
        if type(meta.get(field)) is not int or meta[field] < 0:
            raise ValueError(f'Некорректное количество: {field}')
    if meta['train_rows'] + meta['test_rows'] != dataset_meta['rows']:
        raise ValueError('Размеры разбиения не совпадают с датасетом')
    if meta['train_positive'] + meta['test_positive'] != dataset_meta['positive_count']:
        raise ValueError('Число положительных классов не совпадает')
    if min(meta['train_positive'], meta['test_positive']) == 0 or any(
        meta[p] >= meta[r] for p, r in (('train_positive', 'train_rows'), ('test_positive', 'test_rows'))
    ):
        raise ValueError('Обе части должны содержать оба класса')
    return meta
