"""Evaluate a candidate once on the held-out split; never promote automatically."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from src.train import sha256_file
from src.validation import LABEL_COLUMN, validate_prepared_data


def evaluate_candidate(split_dir: Path, run_dir: Path) -> dict:
    split_dir, run_dir = Path(split_dir), Path(run_dir)
    meta = json.loads((run_dir / 'training_metadata.json').read_text(encoding='utf-8'))
    split_meta = json.loads((split_dir / 'metadata.json').read_text(encoding='utf-8'))
    for field in ('dataset_version', 'split_version', 'source_sha256'):
        if meta[field] != split_meta[field]:
            raise ValueError(f'Evaluation split mismatch: {field}')
    if split_meta['split_strategy'] != 'grouped':
        raise ValueError('Evaluation requires grouped split')
    model_path = run_dir / meta['model_artifact']
    if sha256_file(model_path) != meta['model_artifact_sha256']:
        raise ValueError('Model artifact checksum mismatch')
    X = pd.read_parquet(split_dir / 'X_test.parquet')
    y = pd.read_parquet(split_dir / 'y_test.parquet')[LABEL_COLUMN]
    validate_prepared_data(X, y)
    if len(X) != split_meta['test_rows'] or int(y.sum()) != split_meta['test_positive']:
        raise ValueError('Test data inconsistent with split metadata')
    # Load only models created by this project; joblib/pickle is unsafe for untrusted files.
    model = joblib.load(model_path)
    pred = model.predict(X)
    result = {
        'model_version': meta['model_version'],
        'preset_version': meta['preset_version'],
        'dataset_version': meta['dataset_version'],
        'split_version': meta['split_version'],
        'evaluated_at_utc': datetime.now(timezone.utc).isoformat(),
        'evaluation_rows': len(X),
        'positive_label': 1,
        'accuracy': float(accuracy_score(y, pred)),
        'precision': float(precision_score(y, pred, pos_label=1, zero_division=0)),
        'recall': float(recall_score(y, pred, pos_label=1, zero_division=0)),
        'f1_score': float(f1_score(y, pred, pos_label=1, zero_division=0)),
        'confusion_matrix_labels_0_1': confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        'status': 'candidate_evaluated',
    }
    (run_dir / 'evaluation_metrics.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result



def evaluate_candidate_v2(dataset_version: str, split_version: str, run_dir: Path,
                          history_root: Path = Path('data/history')) -> dict:
    """Evaluate a v2 candidate on its verified held-out split, once."""
    from src.data_split import verify_versioned_split
    from src.training_metadata_v2 import validate_training_metadata_v2

    run_dir = Path(run_dir)
    output = run_dir / 'evaluation_metrics.json'
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Оценка уже существует: {output}')
    meta = json.loads((run_dir / 'training_metadata.json').read_text(encoding='utf-8'))
    split_meta = verify_versioned_split(dataset_version, split_version, history_root)
    required = ('metadata_schema_version', 'dataset_version', 'target_version',
                'split_version', 'preset_version', 'feature_schema_version',
                'source_sha256', 'split_artifacts_sha256', 'preset_sha256', 'training_strategy')
    provenance = {field: meta.get(field) for field in required}
    validate_training_metadata_v2(meta, provenance)
    if meta['dataset_version'] != dataset_version or meta['split_version'] != split_version:
        raise ValueError('Версии модели и тестового разбиения не совпадают')
    for field in ('target_version', 'feature_schema_version', 'source_sha256'):
        if meta[field] != split_meta[field]:
            raise ValueError(f'Несовместимые метаданные: {field}')
    if meta['split_artifacts_sha256'] != split_meta['artifacts_sha256']:
        raise ValueError('Контрольные суммы разбиения не совпадают')
    if meta.get('model_artifact') != 'model.joblib':
        raise ValueError('Неверный путь артефакта модели')
    model_path = run_dir / 'model.joblib'
    if sha256_file(model_path) != meta['model_artifact_sha256']:
        raise ValueError('Контрольная сумма модели не совпадает')
    split_dir = Path(history_root) / dataset_version / 'splits' / split_version
    X = pd.read_parquet(split_dir / 'X_test.parquet')
    y_frame = pd.read_parquet(split_dir / 'y_test.parquet')
    if list(y_frame.columns) != [LABEL_COLUMN]:
        raise ValueError('Неверная схема меток')
    y = y_frame[LABEL_COLUMN]
    validate_prepared_data(X, y)
    if len(X) != split_meta['test_rows'] or int(y.sum()) != split_meta['test_positive']:
        raise ValueError('Тестовая выборка не соответствует метаданным')
    # joblib/pickle is unsafe for untrusted artifacts. Only load trusted local models.
    model = joblib.load(model_path)
    pred = model.predict(X)
    result = {
        'metadata_schema_version': 2,
        'model_version': meta['model_version'],
        'preset_version': meta['preset_version'],
        'dataset_version': dataset_version,
        'target_version': meta['target_version'],
        'feature_schema_version': meta['feature_schema_version'],
        'split_version': split_version,
        'model_artifact_sha256': meta['model_artifact_sha256'],
        'split_artifacts_sha256': split_meta['artifacts_sha256'],
        'evaluated_at_utc': datetime.now(timezone.utc).isoformat(),
        'evaluation_rows': len(X),
        'positive_label': 1,
        'accuracy': float(accuracy_score(y, pred)),
        'precision': float(precision_score(y, pred, pos_label=1, zero_division=0)),
        'recall': float(recall_score(y, pred, pos_label=1, zero_division=0)),
        'f1_score': float(f1_score(y, pred, pos_label=1, zero_division=0)),
        'confusion_matrix_labels_0_1': confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        'status': 'candidate_evaluated',
    }
    # Exclusive creation: never silently overwrite a prior evaluation.
    with output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    return result



def main():
    p = argparse.ArgumentParser()
    p.add_argument('--splits', type=Path, default=Path('data/splits'))
    p.add_argument('--run-dir', type=Path, default=Path('artifacts/runs/baseline_run_001'))
    p.add_argument('--dataset-version', default=None)
    p.add_argument('--split-version', default=None)
    p.add_argument('--history-root', type=Path, default=Path('data/history'))
    a = p.parse_args()
    if a.dataset_version is None:
        if a.split_version is not None or a.history_root != Path('data/history'):
            p.error('--split-version и --history-root требуют --dataset-version')
        result = evaluate_candidate(a.splits, a.run_dir)
    else:
        if a.split_version is None:
            p.error('--dataset-version требует --split-version')
        if a.splits != Path('data/splits'):
            p.error('В режиме v2 --splits не используется')
        if a.run_dir == Path('artifacts/runs/baseline_run_001'):
            p.error('Для v2 явно укажите --run-dir')
        result = evaluate_candidate_v2(a.dataset_version, a.split_version,
                                       a.run_dir, a.history_root)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
