"""Persist a deterministic stratified split, with row identity checks."""
import argparse
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from pandas.util import hash_pandas_object
from src.validation import LABEL_COLUMN, validate_prepared_data, validate_split, validate_split_metadata
from src.dataset_registry import verify_dataset, sha256_file


def split_dataset(prepared_dir: Path, output_dir: Path, test_size=0.2, random_state=42, strategy="grouped", source_metadata_path=None) -> dict:
    prepared_dir, output_dir = Path(prepared_dir), Path(output_dir)
    X = pd.read_parquet(prepared_dir / 'features.parquet')
    y = pd.read_parquet(prepared_dir / 'labels.parquet')[LABEL_COLUMN]
    validate_prepared_data(X, y)
    if strategy not in ("historical", "grouped"):
        raise ValueError("strategy must be 'historical' or 'grouped'")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if strategy == "historical":
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
    else:
        # Group identical feature vectors, even if their labels disagree.
        # Hash collisions are theoretically possible; verify exact disjointness below.
        groups = hash_pandas_object(X, index=False)
        n_splits = round(1 / test_size)
        if n_splits < 2 or n_splits > 20:
            raise ValueError("Grouped split requires a test fraction between ~0.05 and 0.5")
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        candidates = list(cv.split(X, y, groups))
        overall_rate = float(y.mean())
        train_idx, test_idx = min(
            candidates,
            key=lambda pair: (
                abs(len(pair[1]) / len(X) - test_size)
                + abs(float(y.iloc[pair[1]].mean()) - overall_rate)
            ),
        )
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        # Compare full feature tuples, not just index or hash.
        left = pd.MultiIndex.from_frame(X_train)
        right = pd.MultiIndex.from_frame(X_test)
        if len(left.intersection(right)):
            raise ValueError("Identical feature records crossed the split boundary")
    validate_split(X_train, X_test, y_train, y_test)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, obj in [('X_train', X_train), ('X_test', X_test)]:
        obj.to_parquet(output_dir / f'{name}.parquet', index=True)
    for name, obj in [('y_train', y_train), ('y_test', y_test)]:
        obj.to_frame().to_parquet(output_dir / f'{name}.parquet', index=True)
    source_metadata = json.loads((Path(source_metadata_path) if source_metadata_path is not None else prepared_dir / 'metadata.json').read_text())
    metadata = {
        'source_sha256': source_metadata['source_sha256'],
        'target_threshold': source_metadata['target_threshold'],
        'test_size': test_size, 'random_state': random_state,
        'split_strategy': strategy,
        'actual_test_fraction': len(X_test) / len(X),
        'train_positive_rate': float(y_train.mean()),
        'test_positive_rate': float(y_test.mean()),
        'train_rows': len(X_train), 'test_rows': len(X_test),
        'train_positive': int(y_train.sum()), 'test_positive': int(y_test.sum()),
    }
    (output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return metadata



_SPLIT_ID = re.compile(r"[a-z][a-z0-9_]*_v[1-9][0-9]*\Z")
_SPLIT_FILES = ('X_train.parquet', 'X_test.parquet', 'y_train.parquet', 'y_test.parquet')


def split_versioned_dataset(dataset_version: str, split_version: str,
                            history_root: Path = Path('data/history'),
                            test_size: float = 0.2, random_state: int = 42) -> dict:
    """Create one immutable grouped split under a registered dataset."""
    if not isinstance(split_version, str) or not _SPLIT_ID.fullmatch(split_version):
        raise ValueError('Некорректный split_version')
    if type(random_state) is not int or random_state < 0:
        raise ValueError('Некорректный random_state')
    if isinstance(test_size, bool) or not isinstance(test_size, (int, float)) or not 0 < test_size < 1:
        raise ValueError('Некорректный test_size')
    dataset_meta = verify_dataset(dataset_version, history_root)
    root = Path(history_root) / dataset_version
    split_root = root / 'splits'
    split_root.mkdir(exist_ok=True)
    destination = split_root / split_version
    lock = split_root / ('.' + split_version + '.lock')
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise FileExistsError('Разбиение уже создаётся') from exc
    os.close(fd)
    stage = None
    try:
        if destination.exists() or destination.is_symlink():
            raise FileExistsError('Версия разбиения уже существует')
        stage = Path(tempfile.mkdtemp(prefix='.split-staging-', dir=split_root))
        original = split_dataset(root / 'processed', stage, test_size, random_state, strategy='grouped', source_metadata_path=root / 'metadata.json')
        metadata = {
            'metadata_schema_version': 2,
            'dataset_version': dataset_meta['dataset_version'],
            'target_version': dataset_meta['target_version'],
            'feature_schema_version': dataset_meta['feature_schema_version'],
            'source_sha256': dataset_meta['source_sha256'],
            'target_threshold': dataset_meta['target_threshold'],
            'split_version': split_version,
            'split_strategy': 'grouped',
            'test_size': float(test_size),
            'random_state': random_state,
            'train_rows': original['train_rows'], 'test_rows': original['test_rows'],
            'train_positive': original['train_positive'], 'test_positive': original['test_positive'],
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'artifacts_sha256': {name: sha256_file(stage / name) for name in _SPLIT_FILES},
        }
        validate_split_metadata(metadata, dataset_meta)
        (stage / 'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        if destination.exists():
            raise FileExistsError('Версия разбиения уже существует')
        os.rename(stage, destination)
        stage = None
        return metadata
    finally:
        if stage is not None:
            shutil.rmtree(stage)
        lock.unlink(missing_ok=True)


def verify_versioned_split(dataset_version: str, split_version: str,
                           history_root: Path = Path('data/history')) -> dict:
    if not isinstance(split_version, str) or not _SPLIT_ID.fullmatch(split_version):
        raise ValueError('Некорректный split_version')
    dataset_meta = verify_dataset(dataset_version, history_root)
    root = Path(history_root) / dataset_version / 'splits' / split_version
    meta = json.loads((root / 'metadata.json').read_text(encoding='utf-8'))
    validate_split_metadata(meta, dataset_meta)
    if meta['split_version'] != split_version or set(meta.get('artifacts_sha256', {})) != set(_SPLIT_FILES):
        raise ValueError('Неверный состав разбиения')
    for name in _SPLIT_FILES:
        if sha256_file(root / name) != meta['artifacts_sha256'][name]:
            raise ValueError('Контрольная сумма разбиения не совпадает: ' + name)
    return meta

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=Path('data/processed'))
    parser.add_argument('--output', type=Path, default=Path('data/splits'))
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--strategy', choices=['grouped', 'historical'], default='grouped')
    parser.add_argument('--dataset-version', type=str, default=None)
    parser.add_argument('--split-version', type=str, default=None)
    parser.add_argument('--history-root', type=Path, default=Path('data/history'))
    args = parser.parse_args()
    if args.dataset_version is None:
        if args.split_version is not None or args.history_root != Path('data/history'):
            parser.error('--split-version и --history-root требуют --dataset-version')
        result = split_dataset(args.input, args.output, args.test_size, args.seed, args.strategy)
    else:
        if args.split_version is None:
            parser.error('--dataset-version требует --split-version')
        if args.input != Path('data/processed') or args.output != Path('data/splits') or args.strategy != 'grouped':
            parser.error('В режиме v2 используйте зарегистрированный датасет и grouped')
        result = split_versioned_dataset(args.dataset_version, args.split_version,
                                         args.history_root, args.test_size, args.seed)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
