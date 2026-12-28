"""Fail-closed comparison policy for v2. Never promotes or loads models."""
import json
import math
from decimal import Decimal
from pathlib import Path

METRICS = ('accuracy', 'precision', 'recall', 'f1_score')


def _unit(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'Invalid {name}: expected finite number in [0,1]')
    return float(value)


def load_policy(path):
    policy = json.loads(Path(path).read_text(encoding='utf-8'))
    required = ('policy_id', 'policy_schema_version', 'status', 'primary_metric', 'positive_label',
                'minimum_recall', 'maximum_precision_drop', 'require_f1_improvement',
                'require_same_control_dataset', 'require_independent_grouped_holdout',
                'require_compatible_target', 'require_compatible_feature_schema',
                'require_uncertainty_review', 'promotion_performed')
    if not isinstance(policy, dict) or any(k not in policy for k in required):
        raise ValueError('Incomplete policy')
    if policy['policy_id'] != 'model_acceptance_v2' or policy['policy_schema_version'] != 1:
        raise ValueError('Unexpected policy identity')
    if policy['status'] not in ('draft_thresholds_pending', 'approved'):
        raise ValueError('Invalid policy status')
    if policy['primary_metric'] != 'f1_score' or policy['positive_label'] != 1 or policy['promotion_performed'] is not False:
        raise ValueError('Invalid policy invariants')
    for name in ('require_f1_improvement', 'require_same_control_dataset',
                 'require_independent_grouped_holdout', 'require_compatible_target',
                 'require_compatible_feature_schema', 'require_uncertainty_review'):
        if policy[name] is not True:
            raise ValueError(f'Required safety condition disabled: {name}')
    for name in ('minimum_recall', 'maximum_precision_drop'):
        if policy[name] is not None:
            _unit(policy[name], name)
    if policy['status'] == 'approved' and any(policy[k] is None for k in ('minimum_recall', 'maximum_precision_drop')):
        raise ValueError('Approved policy requires numeric thresholds')
    return policy


def evaluate_acceptability(policy, baseline, candidate, evidence):
    """Return a review recommendation, never an authorization to promote.

    evidence is a signed-off comparison report summary with explicit booleans.
    """
    if not isinstance(policy, dict):
        raise ValueError('Invalid policy')
    # Revalidate even if caller passes a manually constructed dict.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / 'policy.json'
        p.write_text(json.dumps(policy), encoding='utf-8')
        policy = load_policy(p)
    if not isinstance(baseline, dict) or not isinstance(candidate, dict) or not isinstance(evidence, dict):
        raise ValueError('Metrics and evidence must be objects')
    b = {name: _unit(baseline.get(name), 'baseline.' + name) for name in METRICS}
    c = {name: _unit(candidate.get(name), 'candidate.' + name) for name in METRICS}
    required_evidence = ('same_control_dataset', 'independent_grouped_holdout', 'compatible_target',
                         'compatible_feature_schema', 'uncertainty_reviewed')
    if any(type(evidence.get(k)) is not bool for k in required_evidence):
        raise ValueError('Comparison evidence must explicitly specify all safety checks')
    checks = {
        'same_control_dataset': evidence['same_control_dataset'],
        'independent_grouped_holdout': evidence['independent_grouped_holdout'],
        'compatible_target': evidence['compatible_target'],
        'compatible_feature_schema': evidence['compatible_feature_schema'],
        'uncertainty_reviewed': evidence['uncertainty_reviewed'],
        'f1_improved': c['f1_score'] > b['f1_score'],
        'recall_floor': policy['minimum_recall'] is not None and c['recall'] >= policy['minimum_recall'],
        'precision_drop': policy['maximum_precision_drop'] is not None and Decimal(str(b['precision'])) - Decimal(str(c['precision'])) <= Decimal(str(policy['maximum_precision_drop'])),
    }
    ready = policy['status'] == 'approved' and all(checks.values())
    return {
        'policy_id': policy['policy_id'],
        'status': 'eligible_for_manual_review' if ready else 'not_eligible',
        'checks': checks,
        'thresholds_pending': policy['status'] != 'approved',
        'promotion_performed': False,
    }
