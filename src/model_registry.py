"""Local, auditable model registry. No model deserialization is performed.

The registry is single-writer only. Keep its generated state outside Git.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
REQUIRED_METRICS = ('accuracy', 'precision', 'recall', 'f1_score')


def _now():
    return datetime.now(timezone.utc).isoformat()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _id(value):
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise ValueError(f'Invalid model identifier: {value!r}')
    return value


def _atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.tmp-', suffix='.json')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(obj, stream, indent=2, ensure_ascii=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _append_event(root, event):
    history = root / 'model_history.jsonl'
    with history.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'timestamp_utc': _now(), **event}, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def _candidate(root, model_id):
    return root / 'candidates' / _id(model_id)


def _verify(candidate, expected_id=None):
    """Validate candidate metadata and integrity without loading pickle data."""
    meta = _read(candidate / 'training_metadata.json')
    metrics = _read(candidate / 'evaluation_metrics.json')
    model_id = _id(meta['model_version'])
    if expected_id is not None and model_id != expected_id:
        raise ValueError('Candidate model ID mismatch')
    if meta.get('status') != 'candidate' or metrics.get('status') != 'candidate_evaluated':
        raise ValueError('Candidate is not trained and evaluated')
    if meta.get('metadata_schema_version') == 2:
        if metrics.get('metadata_schema_version') != 2:
            raise ValueError('V2 evaluation schema mismatch')
        for field in ('target_version', 'feature_schema_version', 'model_artifact_sha256'):
            if meta.get(field) != metrics.get(field):
                raise ValueError(f'V2 metadata disagreement: {field}')
        if meta.get('split_artifacts_sha256') != metrics.get('split_artifacts_sha256'):
            raise ValueError('V2 split checksum disagreement')
        if metrics.get('registration_review_required') is not True or metrics.get('promotion_performed') is not False:
            raise ValueError('V2 requires a reviewed snapshot without promotion')
        if metrics.get('evaluation_source') != 'v2_existing_held_out_grouped_test':
            raise ValueError('V2 evaluation source mismatch')
        if not isinstance(metrics.get('evaluation_metrics_sha256'), str) or not re.fullmatch(r'[0-9a-f]{64}', metrics['evaluation_metrics_sha256']):
            raise ValueError('Invalid source evaluation checksum')
        source_metrics = candidate / 'source_evaluation_metrics.json'
        if not source_metrics.is_file() or _sha(source_metrics) != metrics['evaluation_metrics_sha256']:
            raise ValueError('V2 source evaluation integrity failure')
        if not isinstance(meta.get('preset_sha256'), str) or not re.fullmatch(r'[0-9a-f]{64}', meta['preset_sha256']):
            raise ValueError('Invalid preset checksum')
    elif meta.get('metadata_schema_version') is not None:
        raise ValueError('Unsupported metadata schema')
    if meta.get('model_artifact') != 'model.joblib':
        raise ValueError('Unexpected model artifact name')
    for field in ('model_version', 'preset_version', 'dataset_version', 'split_version'):
        if meta[field] != metrics[field]:
            raise ValueError(f'Metadata disagreement: {field}')
    for metric in REQUIRED_METRICS:
        value = metrics.get(metric)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f'Invalid metric: {metric}')
    if not (candidate / 'model.joblib').is_file():
        raise ValueError('Model artifact missing')
    if _sha(candidate / 'model.joblib') != meta['model_artifact_sha256']:
        raise ValueError('Model artifact checksum mismatch')
    return meta, metrics


def register_candidate(source_dir, registry_root=Path('artifacts/registry')):
    """Copy an evaluated run into immutable local registry storage."""
    source_dir, root = Path(source_dir), Path(registry_root)
    meta, metrics = _verify(source_dir)
    model_id = _id(meta['model_version'])
    target = _candidate(root, model_id)
    if target.exists():
        raise FileExistsError(f'Candidate already registered: {model_id}')
    root.mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.register-', dir=target.parent))
    try:
        filenames = ['model.joblib', 'training_metadata.json', 'evaluation_metrics.json']
        if meta.get('metadata_schema_version') == 2:
            filenames.append('source_evaluation_metrics.json')
        for filename in filenames:
            shutil.copy2(source_dir / filename, staging / filename)
        _verify(staging, model_id)
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    _append_event(root, {
        'event': 'candidate_registered', 'model_version': model_id,
        'preset_version': meta['preset_version'], 'dataset_version': meta['dataset_version'],
        'split_version': meta['split_version'], 'artifact_sha256': meta['model_artifact_sha256'],
        'f1_score': metrics['f1_score'],
    })
    return {'model_version': model_id, 'status': 'registered_candidate', 'registry_path': str(target)}


def get_active(registry_root=Path('artifacts/registry')):
    root = Path(registry_root)
    pointer = root / 'active_model.json'
    if not pointer.exists():
        return None
    active = _read(pointer)
    model_id = _id(active['model_version'])
    _verify(_candidate(root, model_id), model_id)
    return active


def promote_model(model_id, reason, registry_root=Path('artifacts/registry'), approve=False):
    """Explicit approval required; never silently replace the active model."""
    if not approve:
        raise PermissionError('Promotion requires --approve')
    if not isinstance(reason, str) or len(reason.strip()) < 12:
        raise ValueError('Provide a meaningful approval reason (12+ characters)')
    root = Path(registry_root)
    model_id = _id(model_id)
    meta, metrics = _verify(_candidate(root, model_id), model_id)
    if meta.get('metadata_schema_version') == 2:
        raise PermissionError('V2 promotion blocked pending approved comparable evaluation policy')
    previous = get_active(root)
    if previous and previous['model_version'] == model_id:
        raise ValueError('Model is already active')
    pointer = {
        'model_version': model_id,
        'preset_version': meta['preset_version'],
        'dataset_version': meta['dataset_version'],
        'split_version': meta['split_version'],
        'artifact_sha256': meta['model_artifact_sha256'],
        'approved_at_utc': _now(), 'approval_reason': reason.strip(),
    }
    _append_event(root, {
        'event': 'model_promoted', 'previous_model_version': previous['model_version'] if previous else None,
        'model_version': model_id, 'reason': reason.strip(),
        'old_preset': previous['preset_version'] if previous else None,
        'new_preset': meta['preset_version'], 'metrics': {k: metrics[k] for k in REQUIRED_METRICS},
    })
    _atomic_json(root / 'active_model.json', pointer)
    return pointer


def bootstrap_model(model_id, reason, registry_root=Path('artifacts/registry'), approve=False):
    """Activate the first registered model only, with explicit approval.

    Single-writer operation. The exclusive pointer creation prevents overwriting
    an existing active model; the audit record is appended after creation.
    """
    if not approve:
        raise PermissionError('Bootstrap requires --approve')
    if not isinstance(reason, str) or len(reason.strip()) < 12:
        raise ValueError('Provide a meaningful approval reason (12+ characters)')
    root = Path(registry_root)
    model_id = _id(model_id)
    pointer_path = root / 'active_model.json'
    if pointer_path.exists() or pointer_path.is_symlink():
        raise FileExistsError('Active model already exists; bootstrap is forbidden')
    meta, metrics = _verify(_candidate(root, model_id), model_id)
    pointer = {
        'model_version': model_id,
        'preset_version': meta['preset_version'],
        'dataset_version': meta['dataset_version'],
        'split_version': meta['split_version'],
        'artifact_sha256': meta['model_artifact_sha256'],
        'approved_at_utc': _now(),
        'approval_reason': reason.strip(),
        'activation_type': 'bootstrap',
    }
    fd = os.open(pointer_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        json.dump(pointer, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    _append_event(root, {
        'event': 'model_bootstrapped',
        'previous_model_version': None,
        'model_version': model_id,
        'reason': reason.strip(),
        'metrics': {k: metrics[k] for k in REQUIRED_METRICS},
    })
    return pointer


def rollback_model(model_id, reason, registry_root=Path('artifacts/registry'), approve=False):
    """Rollback is an explicitly approved promotion of a prior candidate."""
    if not approve:
        raise PermissionError('Rollback requires --approve')
    result = promote_model(model_id, 'Rollback: ' + reason, registry_root, approve=True)
    _append_event(Path(registry_root), {'event': 'model_rollback', 'model_version': model_id, 'reason': reason})
    return result


def main():
    parser = argparse.ArgumentParser(description='Local model registry')
    parser.add_argument('--registry', type=Path, default=Path('artifacts/registry'))
    commands = parser.add_subparsers(dest='command', required=True)
    reg = commands.add_parser('register')
    reg.add_argument('--source', type=Path, required=True)
    for name in ('promote', 'rollback', 'bootstrap'):
        sub = commands.add_parser(name)
        sub.add_argument('--model-id', required=True)
        sub.add_argument('--reason', required=True)
        sub.add_argument('--approve', action='store_true')
    commands.add_parser('active')
    args = parser.parse_args()
    if args.command == 'register':
        result = register_candidate(args.source, args.registry)
    elif args.command == 'promote':
        result = promote_model(args.model_id, args.reason, args.registry, args.approve)
    elif args.command == 'rollback':
        result = rollback_model(args.model_id, args.reason, args.registry, args.approve)
    elif args.command == 'bootstrap':
        result = bootstrap_model(args.model_id, args.reason, args.registry, args.approve)
    else:
        result = get_active(args.registry)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
