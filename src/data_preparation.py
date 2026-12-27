"""Load and prepare red-wine data without fitting any transformations."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from src.validation import FEATURE_COLUMNS, LABEL_COLUMN, validate_raw_data, validate_prepared_data


def prepare_dataset(raw_path: Path, output_dir: Path, threshold: int = 7) -> dict:
    if not isinstance(threshold, int) or not 3 <= threshold <= 8:
        raise ValueError('Threshold must be an integer from 3 to 8')
    raw_path = Path(raw_path)
    output_dir = Path(output_dir)
    df = pd.read_csv(raw_path, sep=';')
    validate_raw_data(df)
    # Preserve original row identities for leakage checks across persisted splits.
    X = df.loc[:, list(FEATURE_COLUMNS)].copy()
    y = pd.Series((df['quality'] >= threshold).astype('int8'),
                  index=df.index, name=LABEL_COLUMN)
    validate_prepared_data(X, y)
    output_dir.mkdir(parents=True, exist_ok=True)
    X.to_parquet(output_dir / 'features.parquet', index=True)
    y.to_frame().to_parquet(output_dir / 'labels.parquet', index=True)
    metadata = {
        'source_sha256': hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        'target_threshold': threshold,
        'rows': len(df),
        'feature_columns': list(FEATURE_COLUMNS),
        'positive_count': int(y.sum()),
        'duplicate_rows_in_raw': int(df.duplicated().sum()),
    }
    (output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return metadata



def prepare_versioned_dataset(
    raw_path: Path,
    dataset_version: str,
    target_config_path: Path,
    history_root: Path = Path('data/history'),
) -> dict:
    """Opt-in v2 preparation; legacy outputs are never touched."""
    from src.dataset_registry import register_dataset, verify_dataset
    from src.validation import validate_target_config

    config = json.loads(Path(target_config_path).read_text(encoding='utf-8'))
    validate_target_config(config)
    # Prepare into an isolated scratch directory. Never use data/processed here.
    with TemporaryDirectory(prefix='prod3-preparation-') as scratch:
        temp = Path(scratch)
        prepare_dataset(Path(raw_path), temp, threshold=config['threshold'])
        register_dataset(
            dataset_version=dataset_version,
            raw_path=Path(raw_path),
            features_path=temp / 'features.parquet',
            labels_path=temp / 'labels.parquet',
            target_config=config,
            history_root=Path(history_root),
        )
    return verify_dataset(dataset_version, history_root=Path(history_root))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=Path('data/winequality-red.csv'))
    parser.add_argument('--output', type=Path, default=Path('data/processed'))
    parser.add_argument('--threshold', type=int, default=7)
    parser.add_argument('--dataset-version', type=str, default=None,
                        help='Включить режим v2 и зарегистрировать dataset_vN')
    parser.add_argument('--target-config', type=Path, default=None,
                        help='JSON-конфигурация цели для режима v2')
    parser.add_argument('--history-root', type=Path, default=Path('data/history'))
    args = parser.parse_args()
    if args.dataset_version is None:
        if args.target_config is not None or args.history_root != Path('data/history'):
            parser.error('--target-config и --history-root требуют --dataset-version')
        result = prepare_dataset(args.input, args.output, args.threshold)
    else:
        if args.target_config is None:
            parser.error('--dataset-version требует --target-config')
        if args.output != Path('data/processed') or args.threshold != 7:
            parser.error('В режиме v2 нельзя задавать --output или --threshold; используйте --target-config')
        result = prepare_versioned_dataset(args.input, args.dataset_version,
                                           args.target_config, args.history_root)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
