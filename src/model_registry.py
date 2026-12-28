"""Local, auditable model registry. Only promotion preflight loads trusted models.

The registry is single-writer only. Keep its generated state outside Git.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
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
    meta, _ = _verify(_candidate(root, model_id), model_id)
    for field in ('model_version', 'preset_version', 'dataset_version', 'split_version'):
        if active.get(field) != meta[field]:
            raise ValueError(f'Inconsistent active pointer: {field}')
    if active.get('artifact_sha256') != meta['model_artifact_sha256']:
        raise ValueError('Active pointer checksum mismatch')
    return active


def _transition(model_id, reason, registry_root, approve, *, force=False,
                operator=None, comparison_report=None, attestation=None,
                operation='promote'):
    from src.model_loading import load_candidate_model
    from src.promotion_policy import assess_promotion

    if approve is not True:
        raise PermissionError(f'{operation.capitalize()} requires --approve')
    if type(force) is not bool:
        raise ValueError('force must be boolean')
    if not isinstance(reason, str) or len(reason.strip()) < 12:
        raise ValueError('Provide a meaningful approval reason (12+ characters)')
    if operator is not None and (not isinstance(operator, str) or not operator.strip()):
        raise ValueError('Operator identifier must be nonempty')
    root = Path(registry_root)
    model_id = _id(model_id)
    candidate = _candidate(root, model_id)
    meta, metrics = _verify(candidate, model_id)
    previous = get_active(root)
    if previous is None:
        raise PermissionError('No active model; use bootstrap for initial activation')
    if previous['model_version'] == model_id:
        raise ValueError('Model is already active')
    if operation == 'rollback':
        events = [_read_event(line) for line in (root / 'model_history.jsonl').read_text(encoding='utf-8').splitlines()]
        if not any(e.get('event') in ('model_promoted', 'model_bootstrapped', 'model_rollback')
                   and (e.get('model_version') == model_id and
                        e.get('artifact_sha256', meta['model_artifact_sha256']) == meta['model_artifact_sha256']
                        or e.get('previous_model_version') == model_id and
                        e.get('previous_artifact_sha256', meta['model_artifact_sha256']) == meta['model_artifact_sha256'])
                   for e in events):
            raise ValueError('Rollback requires a previously active model; use promote for a new candidate')
    # These checks are never bypassed, even with --force.
    if meta.get('metadata_schema_version') == 2:
        original = _read(candidate / 'source_evaluation_metrics.json')
        for field in (*REQUIRED_METRICS, 'model_version', 'preset_version', 'dataset_version',
                      'split_version', 'target_version', 'feature_schema_version',
                      'model_artifact_sha256', 'split_artifacts_sha256', 'metadata_schema_version', 'status'):
            if original.get(field) != metrics.get(field):
                raise ValueError(f'V2 evaluation snapshot disagreement: {field}')
    load_candidate_model(candidate / 'model.joblib', meta)
    advice = assess_promotion(previous, meta, metrics,
                              comparison_report=comparison_report, attestation=attestation)
    if not advice['quality_policy_passed'] and not force:
        raise PermissionError('Quality override requires --force: ' + '; '.join(advice['warnings']))
    # Single writer only; recheck active pointer and candidate after preflight.
    if get_active(root) != previous or _verify(candidate, model_id) != (meta, metrics):
        raise ValueError('Registry changed during promotion; retry after review')
    transition_id = uuid.uuid4().hex
    approval_type = 'manual_override' if not advice['quality_policy_passed'] else 'manual_policy_passed'
    pointer = {
        'model_version': model_id,
        'preset_version': meta['preset_version'],
        'dataset_version': meta['dataset_version'],
        'split_version': meta['split_version'],
        'artifact_sha256': meta['model_artifact_sha256'],
        'approved_at_utc': _now(), 'approval_reason': reason.strip(),
        'activation_type': operation, 'transition_id': transition_id,
        'approval_type': approval_type, 'force': force,
        'operator': operator.strip() if operator else None,
        'quality_policy_passed': advice['quality_policy_passed'],
    }
    details = {
        'transition_id': transition_id, 'operation': operation,
        'previous_model_version': previous['model_version'],
        'previous_artifact_sha256': previous['artifact_sha256'],
        'model_version': model_id, 'artifact_sha256': meta['model_artifact_sha256'],
        'reason': reason.strip(), 'operator': pointer['operator'],
        'approval_type': approval_type, 'force': force, 'technical_checks_passed': True,
        'old_preset': previous['preset_version'], 'new_preset': meta['preset_version'],
        'metrics': {k: metrics[k] for k in REQUIRED_METRICS}, **advice,
    }
    _append_event(root, {'event': 'model_transition_intended', **details})
    try:
        _atomic_json(root / 'active_model.json', pointer)
    except Exception:
        _append_event(root, {'event': 'model_transition_failed', **details})
        raise
    try:
        _append_event(root, {'event': 'model_rollback' if operation == 'rollback' else 'model_promoted', **details})
    except OSError as exc:
        raise RuntimeError('Pointer already updated; audit completion failed. Inspect active pointer and intent before retrying.') from exc
    return pointer


def _read_event(line):
    return json.loads(line)


def promote_model(model_id, reason, registry_root=Path('artifacts/registry'), approve=False,
                  *, force=False, operator=None, comparison_report=None, attestation=None):
    """Explicit approval with optional quality override; never bypass integrity."""
    return _transition(model_id, reason, registry_root, approve, force=force,
                       operator=operator, comparison_report=comparison_report, attestation=attestation)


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


def rollback_model(model_id, reason, registry_root=Path('artifacts/registry'), approve=False,
                   *, force=False, operator=None, comparison_report=None, attestation=None):
    """Explicitly restore a previously active model, with the same checks."""
    return _transition(model_id, reason, registry_root, approve, force=force,
                       operator=operator, comparison_report=comparison_report,
                       attestation=attestation, operation='rollback')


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
        if name != 'bootstrap':
            sub.add_argument('--force', action='store_true')
            sub.add_argument('--operator')
            sub.add_argument('--comparison-report', type=Path)
            sub.add_argument('--attestation', type=Path)
    commands.add_parser('active')
    args = parser.parse_args()
    if args.command == 'register':
        result = register_candidate(args.source, args.registry)
    elif args.command == 'promote':
        result = promote_model(args.model_id, args.reason, args.registry, args.approve,
                                 force=args.force, operator=args.operator,
                                 comparison_report=args.comparison_report, attestation=args.attestation)
    elif args.command == 'rollback':
        result = rollback_model(args.model_id, args.reason, args.registry, args.approve,
                                 force=args.force, operator=args.operator,
                                 comparison_report=args.comparison_report, attestation=args.attestation)
    elif args.command == 'bootstrap':
        result = bootstrap_model(args.model_id, args.reason, args.registry, args.approve)
    else:
        result = get_active(args.registry)
    if args.command in ('promote', 'rollback'):
        import sys
        event = _read_event((args.registry / 'model_history.jsonl').read_text(encoding='utf-8').splitlines()[-1])
        for warning in event.get('warnings', []):
            print('WARNING: ' + warning, file=sys.stderr)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
