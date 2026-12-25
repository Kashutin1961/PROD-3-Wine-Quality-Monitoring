"""Load and prepare red-wine data without fitting any transformations."""
import argparse
import hashlib
import json
from pathlib import Path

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=Path('data/winequality-red.csv'))
    parser.add_argument('--output', type=Path, default=Path('data/processed'))
    parser.add_argument('--threshold', type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(prepare_dataset(args.input, args.output, args.threshold), indent=2))


if __name__ == '__main__':
    main()
