"""Persist a deterministic stratified split, with row identity checks."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from pandas.util import hash_pandas_object
from src.validation import LABEL_COLUMN, validate_prepared_data, validate_split


def split_dataset(prepared_dir: Path, output_dir: Path, test_size=0.2, random_state=42, strategy="grouped") -> dict:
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
    source_metadata = json.loads((prepared_dir / 'metadata.json').read_text())
    metadata = {
        'dataset_version': 'dataset_v1',
        'split_version': f'{strategy}_v1',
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=Path('data/processed'))
    parser.add_argument('--output', type=Path, default=Path('data/splits'))
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--strategy', choices=['grouped', 'historical'], default='grouped')
    args = parser.parse_args()
    print(json.dumps(split_dataset(args.input, args.output, args.test_size, args.seed, args.strategy), indent=2))


if __name__ == '__main__':
    main()
