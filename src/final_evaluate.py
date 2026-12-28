"""One-time held-out assessment of a preselected candidate, without promotion.

Creates a separate registration-ready snapshot; preserves screening artifacts.
Only load trusted joblib files created by this project.
"""
import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from src.validation import LABEL_COLUMN, validate_prepared_data


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def final_evaluate(run_dir, split_dir, comparison_path, output_dir):
    run_dir, split_dir = Path(run_dir), Path(split_dir)
    comparison_path, output_dir = Path(comparison_path), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f'Output already exists: {output_dir}')
    meta = json.loads((run_dir / 'training_metadata.json').read_text(encoding='utf-8'))
    screening = json.loads((run_dir / 'evaluation_metrics.json').read_text(encoding='utf-8'))
    comparison = json.loads(comparison_path.read_text(encoding='utf-8'))
    split = json.loads((split_dir / 'metadata.json').read_text(encoding='utf-8'))
    if meta.get('status') != 'candidate' or screening.get('status') != 'screening_only':
        raise ValueError('Expected a trained candidate with screening-only results')
    if comparison.get('recommendation') != 'eligible_for_manual_review' or comparison.get('promotion_performed') is not False:
        raise ValueError('Optimization procedure has not passed manual-review eligibility')
    if comparison.get('acceptance_policy_id') != comparison.get('acceptance_policy', {}).get('policy_id'):
        raise ValueError('Comparison policy identity mismatch')
    if comparison.get('report_type') != 'nested_grouped_cv_strategy_comparison':
        raise ValueError('Unexpected comparison protocol')
    for key in ('dataset_version', 'split_version', 'source_sha256'):
        if meta.get(key) != split.get(key) or comparison.get(key) != split.get(key):
            raise ValueError(f'Dataset or comparison mismatch: {key}')
    if split.get('split_strategy') != 'grouped':
        raise ValueError('Held-out evaluation requires grouped split')
    for key in ('model_version', 'preset_version', 'dataset_version', 'split_version'):
        if screening.get(key) != meta.get(key):
            raise ValueError(f'Screening metadata mismatch: {key}')
    model_path = run_dir / 'model.joblib'
    if meta.get('model_artifact') != 'model.joblib' or digest(model_path) != meta.get('model_artifact_sha256'):
        raise ValueError('Model artifact checksum mismatch')
    X = pd.read_parquet(split_dir / 'X_test.parquet')
    y = pd.read_parquet(split_dir / 'y_test.parquet')[LABEL_COLUMN]
    validate_prepared_data(X, y)
    if len(X) != split['test_rows'] or int(y.sum()) != split['test_positive']:
        raise ValueError('Held-out data does not match split metadata')
    model = joblib.load(model_path)
    pred = model.predict(X)
    metrics = {
        'model_version': meta['model_version'],
        'preset_version': meta['preset_version'],
        'dataset_version': meta['dataset_version'],
        'split_version': meta['split_version'],
        'evaluated_at_utc': datetime.now(timezone.utc).isoformat(),
        'evaluation_source': 'final_held_out_grouped_test',
        'evaluation_rows': len(X), 'positive_label': 1,
        'accuracy': float(accuracy_score(y, pred)),
        'precision': float(precision_score(y, pred, zero_division=0)),
        'recall': float(recall_score(y, pred, zero_division=0)),
        'f1_score': float(f1_score(y, pred, zero_division=0)),
        'confusion_matrix_labels_0_1': confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        'selection_justification': 'Selected optimization procedure after nested grouped CV; final artifact assessed once on held-out test.',
        'selection_comparison_sha256': digest(comparison_path),
        'acceptance_policy_id': comparison['acceptance_policy_id'],
        'status': 'candidate_evaluated',
        'promotion_performed': False,
    }
    # Save a separate immutable snapshot, not a replacement of screening results.
    output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(model_path, output_dir / 'model.joblib')
    shutil.copy2(run_dir / 'training_metadata.json', output_dir / 'training_metadata.json')
    if (run_dir / 'candidate_preset.json').exists():
        shutil.copy2(run_dir / 'candidate_preset.json', output_dir / 'candidate_preset.json')
    shutil.copy2(run_dir / 'evaluation_metrics.json', output_dir / 'screening_metrics.json')
    (output_dir / 'evaluation_metrics.json').write_text(json.dumps(metrics, indent=2) + '\n', encoding='utf-8')
    return metrics



def final_evaluate_v2(run_dir, dataset_version, split_version, output_dir,
                      history_root=Path('data/history')):
    """Create a checked, registration-review snapshot of an already held-out-evaluated v2 candidate.

    The v2 evaluation in evaluate.py already used the held-out test. Re-running
    inference here would not constitute an independent second evaluation.
    """
    from src.data_split import verify_versioned_split
    from src.training_metadata_v2 import validate_training_metadata_v2
    import os
    import tempfile

    run_dir, output_dir, history_root = map(Path, (run_dir, output_dir, history_root))
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f'Каталог уже существует: {output_dir}')
    meta_path = run_dir / 'training_metadata.json'
    evaluation_path = run_dir / 'evaluation_metrics.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    evaluation = json.loads(evaluation_path.read_text(encoding='utf-8'))
    split = verify_versioned_split(dataset_version, split_version, history_root)
    fields = ('metadata_schema_version', 'dataset_version', 'target_version',
              'split_version', 'preset_version', 'feature_schema_version',
              'source_sha256', 'split_artifacts_sha256', 'preset_sha256', 'training_strategy')
    provenance = {field: meta.get(field) for field in fields}
    validate_training_metadata_v2(meta, provenance)
    if meta['dataset_version'] != dataset_version or meta['split_version'] != split_version:
        raise ValueError('Версии кандидата и разбиения не совпадают')
    for field in ('target_version', 'feature_schema_version', 'source_sha256'):
        if meta[field] != split[field]:
            raise ValueError(f'Несовместимые метаданные: {field}')
    if meta['split_artifacts_sha256'] != split['artifacts_sha256']:
        raise ValueError('Контрольные суммы разбиения не совпадают')
    if meta.get('model_artifact') != 'model.joblib':
        raise ValueError('Недопустимый путь модели')
    model_path = run_dir / 'model.joblib'
    if digest(model_path) != meta['model_artifact_sha256']:
        raise ValueError('Контрольная сумма модели не совпадает')
    if evaluation.get('metadata_schema_version') != 2 or evaluation.get('status') != 'candidate_evaluated':
        raise ValueError('Ожидается выполненная оценка кандидата v2')
    for field in ('model_version', 'preset_version', 'dataset_version', 'target_version',
                  'feature_schema_version', 'split_version', 'model_artifact_sha256'):
        if evaluation.get(field) != meta.get(field):
            raise ValueError(f'Оценка не соответствует кандидату: {field}')
    if evaluation.get('split_artifacts_sha256') != split['artifacts_sha256']:
        raise ValueError('Оценка не соответствует тестовому разбиению')
    if evaluation.get('evaluation_rows') != split['test_rows'] or evaluation.get('positive_label') != 1:
        raise ValueError('Некорректные параметры оценки')
    if evaluation.get('promotion_performed') is True:
        raise ValueError('Нельзя использовать результат с автоматическим продвижением')
    snapshot = dict(evaluation)
    snapshot.update(evaluation_source='v2_existing_held_out_grouped_test',
                    selection_justification='Только снимок ранее проведённой оценки; независимая повторная оценка не выполнялась.',
                    evaluation_metrics_sha256=digest(evaluation_path),
                    promotion_performed=False,
                    registration_review_required=True)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.final-v2-', dir=output_dir.parent))
    try:
        shutil.copy2(model_path, staging / 'model.joblib')
        shutil.copy2(meta_path, staging / 'training_metadata.json')
        shutil.copy2(evaluation_path, staging / 'source_evaluation_metrics.json')
        (staging / 'evaluation_metrics.json').write_text(
            json.dumps(snapshot, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        if output_dir.exists() or output_dir.is_symlink():
            raise FileExistsError(f'Каталог уже существует: {output_dir}')
        os.rename(staging, output_dir)
        staging = None
        return snapshot
    finally:
        if staging is not None:
            shutil.rmtree(staging)



def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', type=Path, default=Path('artifacts/runs/optimized_run_001'))
    p.add_argument('--splits', type=Path, default=Path('data/splits'))
    p.add_argument('--comparison', type=Path, default=Path('artifacts/comparisons/comparison_001.json'))
    p.add_argument('--output', type=Path, default=Path('artifacts/runs/model_v2_final_evaluation'))
    p.add_argument('--dataset-version', default=None)
    p.add_argument('--split-version', default=None)
    p.add_argument('--history-root', type=Path, default=Path('data/history'))
    args = p.parse_args()
    if args.dataset_version is None:
        if args.split_version is not None or args.history_root != Path('data/history'):
            p.error('--split-version и --history-root требуют --dataset-version')
        result = final_evaluate(args.run_dir, args.splits, args.comparison, args.output)
    else:
        if args.split_version is None:
            p.error('--dataset-version требует --split-version')
        if args.output == Path('artifacts/runs/model_v2_final_evaluation'):
            p.error('Для v2 явно укажите --output')
        if args.splits != Path('data/splits') or args.comparison != Path('artifacts/comparisons/comparison_001.json'):
            p.error('В режиме v2 --splits и --comparison не используются')
        result = final_evaluate_v2(args.run_dir, args.dataset_version,
                                   args.split_version, args.output, args.history_root)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
