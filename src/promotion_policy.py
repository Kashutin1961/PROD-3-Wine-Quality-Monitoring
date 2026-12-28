"""Read-only promotion advice; operator override does not rewrite evaluation."""
import hashlib
import json
from pathlib import Path

from src.acceptance_policy import evaluate_acceptability, load_policy

DEFAULT_POLICY = Path(__file__).resolve().parents[1] / 'config/policies/model_acceptance_v2.json'
CROSS_CHECKS = (
    'control_rows_labels_groups', 'control_sha256', 'baseline_sha256',
    'candidate_sha256', 'target_version', 'feature_schema_version',
    'group_count', 'row_count',
)
EVIDENCE_CHECKS = (
    'control_integrity', 'training_groups_integrity', 'selection_groups_integrity',
    'baseline_artifact', 'baseline_status', 'baseline_schema',
    'candidate_artifact', 'candidate_status', 'candidate_schema', 'active_identity',
    'no_training_group_overlap', 'no_selection_group_overlap', 'control_has_two_groups',
)


def _digest(payload):
    return hashlib.sha256(payload).hexdigest()


def assess_promotion(previous, candidate_meta, candidate_metrics, *,
                     policy_path=DEFAULT_POLICY, comparison_report=None,
                     attestation=None):
    """Return quality advice and traceable warnings, never change registry state.

    Attestation is explicitly human-supplied, not authenticated or generated
    by this program. Its digest bindings prevent accidental report reuse.
    """
    policy_path = Path(policy_path)
    policy_bytes = policy_path.read_bytes()
    policy = load_policy(policy_path)
    policy_hash = _digest(policy_bytes)
    if _digest(policy_path.read_bytes()) != policy_hash:
        raise ValueError('Policy changed while being read')
    result = dict(policy_id=policy['policy_id'], policy_sha256=policy_hash,
                  quality_policy_passed=False, checks={}, warnings=[],
                  comparison_report_sha256=None, attestation_sha256=None,
                  attested_by=None, control_sha256=None)
    warnings = result['warnings']
    if candidate_metrics['recall'] < (policy['minimum_recall'] or 0):
        warnings.append('Historical held-out Recall below policy floor (not comparable evidence)')
    if previous is None:
        warnings.append('No active model for comparable evaluation')
    if comparison_report is None or attestation is None:
        warnings.append('Independent comparison or external attestation unavailable')
        return result
    try:
        audit_bytes = Path(comparison_report).read_bytes()
        att_bytes = Path(attestation).read_bytes()
        result['comparison_report_sha256'] = _digest(audit_bytes)
        result['attestation_sha256'] = _digest(att_bytes)
        audit, att = json.loads(audit_bytes), json.loads(att_bytes)
        report = audit['comparison']
        manifest = report['control_manifest']
        result['control_sha256'] = manifest['control_sha256']
        if not previous:
            raise ValueError('No current baseline')
        expected = dict(
            attestation_schema_version=1,
            comparison_report_sha256=result['comparison_report_sha256'],
            policy_sha256=policy_hash,
            control_sha256=manifest['control_sha256'],
            baseline_model_version=previous['model_version'],
            baseline_model_sha256=previous['artifact_sha256'],
            candidate_model_version=candidate_meta['model_version'],
            candidate_model_sha256=candidate_meta['model_artifact_sha256'],
            target_version='target_v1',
            feature_schema_version='wine_features_v1',
            independence_confirmed=True,
            uncertainty_reviewed=True,
        )
        for field, value in expected.items():
            if type(att.get(field)) is not type(value) or att[field] != value:
                raise ValueError('Attestation mismatch: ' + field)
        for field in ('reviewer', 'reason'):
            if not isinstance(att.get(field), str) or len(att[field].strip()) < (12 if field == 'reason' else 1):
                raise ValueError('Missing attestation ' + field)
        if audit['report_type'] != 'comparison_audit_v2' or audit.get('promotion_performed') is not False:
            raise ValueError('Unexpected audit type/state')
        if audit.get('policy_sha256') != policy_hash:
            raise ValueError('Audit policy checksum mismatch')
        if report.get('report_type') != 'paired_independent_grouped_control_v2':
            raise ValueError('Unexpected comparison report type')
        for k in ('baseline_model_sha256', 'candidate_model_sha256',
                  'target_version', 'feature_schema_version'):
            if manifest[k] != expected[k]:
                raise ValueError('Comparison identity mismatch: ' + k)
        if not isinstance(manifest['control_sha256'], str) or len(manifest['control_sha256']) != 64 or any(c not in '0123456789abcdef' for c in manifest['control_sha256']):
            raise ValueError('Invalid control checksum')
        if not all(audit['cross_checks'].get(k) is True for k in CROSS_CHECKS):
            raise ValueError('Audit cross-checks failed')
        if not all(audit['evidence']['checks'].get(k) is True for k in EVIDENCE_CHECKS):
            raise ValueError('Audit evidence checks failed')
        evidence = dict(
            same_control_dataset=manifest.get('same_control_rows') is True,
            independent_grouped_holdout=manifest.get('approved_independent_control') is True and manifest.get('no_group_leakage') is True,
            compatible_target=all(manifest.get(k) == 'target_v1' for k in ('baseline_target_version','candidate_target_version','target_version')),
            compatible_feature_schema=all(manifest.get(k) == 'wine_features_v1' for k in ('baseline_feature_schema_version','candidate_feature_schema_version','feature_schema_version')),
            uncertainty_reviewed=manifest.get('uncertainty_reviewed') is True,
        )
        advice = evaluate_acceptability(policy, report['baseline'], report['candidate'], evidence)
        result['checks'] = advice['checks']
        result['attested_by'] = att['reviewer'].strip()
        if advice['status'] != 'eligible_for_manual_review':
            warnings.extend('Quality check failed: ' + k for k, ok in advice['checks'].items() if not ok)
            if advice['thresholds_pending']:
                warnings.append('Policy thresholds not approved')
        elif audit['status'] != 'pending_external_attestation':
            warnings.append('Audit did not reach pending external attestation')
        else:
            result['quality_policy_passed'] = True
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        warnings.append('Comparison evidence invalid or stale: ' + str(exc))
    return result
