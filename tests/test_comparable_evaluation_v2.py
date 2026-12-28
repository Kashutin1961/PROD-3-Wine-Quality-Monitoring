"""Synthetic-only comparison tests. No real model or registry touched."""
import json
import pytest
from src.comparable_evaluation import compare_predictions, paired_group_bootstrap, write_report
from src.acceptance_policy import load_policy

POLICY = 'config/policies/model_acceptance_v2.json'
Y = [0, 1, 0, 1, 0, 1, 0, 1]
BASE = [0, 0, 0, 1, 0, 1, 0, 0]
NEW = [0, 1, 0, 1, 0, 1, 0, 1]
GROUPS = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']


def manifest(**changes):
    d = dict(control_id='control_future_001', control_sha256='a'*64,
             baseline_model_sha256='b'*64, candidate_model_sha256='c'*64,
             target_version='target_v1', baseline_target_version='target_v1', candidate_target_version='target_v1',
             feature_schema_version='wine_features_v1', baseline_feature_schema_version='wine_features_v1',
             candidate_feature_schema_version='wine_features_v1', approved_independent_control=True,
             no_group_leakage=True, same_control_rows=True, uncertainty_reviewed=True)
    d.update(changes)
    return d


def test_comparison_is_deterministic_and_never_promotes():
    p = load_policy(POLICY)
    a = compare_predictions(Y, BASE, NEW, GROUPS, manifest(), p, iterations=100, seed=7)
    b = compare_predictions(Y, BASE, NEW, GROUPS, manifest(), p, iterations=100, seed=7)
    assert a['paired_group_bootstrap_95pct'] == b['paired_group_bootstrap_95pct']
    assert a['policy_result']['status'] == 'pending_evidence_verification'
    assert a['policy_result']['promotion_performed'] is False
    assert a['promotion_performed'] is False
    assert a['delta_candidate_minus_baseline']['f1_score'] > 0
    assert a['rows'] == 8 and a['groups'] == 8


@pytest.mark.parametrize('changes', [
    {'no_group_leakage': False}, {'same_control_rows': False},
    {'candidate_target_version': 'target_v2'},
    {'candidate_feature_schema_version': 'other'},
    {'uncertainty_reviewed': False},
])
def test_failed_evidence_blocks_review(changes):
    result = compare_predictions(Y, BASE, NEW, GROUPS, manifest(**changes), load_policy(POLICY), iterations=100)
    assert result['policy_result']['status'] == 'not_eligible'


def test_invalid_sha_rejected():
    with pytest.raises(ValueError, match='sha256'):
        compare_predictions(Y, BASE, NEW, GROUPS, manifest(control_sha256='bad'), load_policy(POLICY), iterations=100)


def test_invalid_labels_rejected():
    with pytest.raises(ValueError):
        compare_predictions([2] + Y[1:], BASE, NEW, GROUPS, manifest(), load_policy(POLICY), iterations=100)


def test_single_group_rejected():
    with pytest.raises(ValueError, match='two groups'):
        paired_group_bootstrap(Y, BASE, NEW, ['same'] * 8, iterations=100)


def test_write_once(tmp_path):
    path = tmp_path / 'report.json'
    write_report({'promotion_performed': False}, path)
    assert json.loads(path.read_text())['promotion_performed'] is False
    with pytest.raises(FileExistsError):
        write_report({}, path)
