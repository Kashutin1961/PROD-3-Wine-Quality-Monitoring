"""Combine read-only evidence and paired prediction checks into an audit record.

This does not establish historical independence, deserialize models, or promote.
"""
import hashlib
import json

import pandas as pd
from datetime import datetime, timezone
from pathlib import Path

from src.comparison_evidence import verify_evidence
from src.comparable_evaluation import compare_predictions
from src.acceptance_policy import load_policy


def build_audit(evidence_manifest, comparison_manifest, y, baseline_pred,
                candidate_pred, groups, policy_path, *, iterations=1000, seed=42):
    """Fail closed on inconsistent identities; retain rejection reasons."""
    evidence = verify_evidence(evidence_manifest)
    policy_bytes = Path(policy_path).read_bytes()
    policy = load_policy(policy_path)
    if Path(policy_path).read_bytes() != policy_bytes:
        raise ValueError("Policy changed while being read")
    report = compare_predictions(y, baseline_pred, candidate_pred, groups,
                                 comparison_manifest, policy, iterations=iterations, seed=seed)
    try:
        control = pd.read_csv(evidence_manifest['control_csv'])
        control_matches = (list(control['label']) == list(y) and
                           list(control['group_id'].astype(str)) == list(map(str, groups)))
    except (OSError, KeyError, ValueError, TypeError, pd.errors.ParserError):
        control_matches = False
    checks = {
        'control_rows_labels_groups': control_matches,
        'control_sha256': evidence_manifest['control_sha256'] == comparison_manifest['control_sha256'],
        'baseline_sha256': comparison_manifest['baseline_model_sha256'] == _metadata_hash(evidence_manifest['baseline_metadata']),
        'candidate_sha256': comparison_manifest['candidate_model_sha256'] == _metadata_hash(evidence_manifest['candidate_metadata']),
        'target_version': evidence_manifest['target_version'] == comparison_manifest['target_version'],
        'feature_schema_version': evidence_manifest['feature_schema_version'] == comparison_manifest['feature_schema_version'],
        'group_count': report['groups'] >= 2,
        'row_count': report['rows'] > 0,
    }
    reasons = list(evidence['reasons'])
    reasons.extend('Audit cross-check failed: ' + name for name, ok in checks.items() if not ok)
    if report['policy_result']['status'] == 'not_eligible':
        reasons.append('Acceptance policy conditions not met')
    if evidence['status'] == 'rejected' or not all(checks.values()) or report['policy_result']['status'] == 'not_eligible':
        status = 'rejected'
    else:
        status = 'pending_external_attestation'
        reasons.append('Independent control provenance and selection history require external attestation')
    return {
        'report_type': 'comparison_audit_v2',
        'policy_sha256': hashlib.sha256(policy_bytes).hexdigest(),
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': status,
        'reasons': reasons,
        'evidence': evidence,
        'cross_checks': checks,
        'comparison': report,
        'external_attestation_complete': False,
        'promotion_performed': False,
    }


def _metadata_hash(path):
    try:
        meta = json.loads(Path(path).read_text(encoding='utf-8'))
        return meta['model_artifact_sha256']
    except (OSError, ValueError, KeyError, TypeError):
        return None


def write_audit(audit, output_path):
    """Write-once audit JSON; never updates active_model.json."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
        f.write('\n')
    return path
