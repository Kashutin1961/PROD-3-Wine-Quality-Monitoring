"""Boundary tests for the approved thresholds, using only synthetic metrics."""
from pathlib import Path
import pytest
from src.acceptance_policy import load_policy, evaluate_acceptability

POLICY = Path('config/policies/model_acceptance_v2.json')
BASE = dict(accuracy=.75, precision=.40, recall=.82, f1_score=.50)
EVIDENCE = dict(same_control_dataset=True, independent_grouped_holdout=True,
                compatible_target=True, compatible_feature_schema=True, uncertainty_reviewed=True)


def test_approved_policy_values():
    p = load_policy(POLICY)
    assert p['status'] == 'approved'
    assert p['minimum_recall'] == .80
    assert p['maximum_precision_drop'] == .03
    assert p['promotion_performed'] is False


def test_exact_recall_and_precision_boundaries_pass():
    candidate = dict(accuracy=.70, precision=.37, recall=.80, f1_score=.51)
    result = evaluate_acceptability(load_policy(POLICY), BASE, candidate, EVIDENCE)
    assert result['status'] == 'eligible_for_manual_review'
    assert result['promotion_performed'] is False


@pytest.mark.parametrize('changes', [
    {'recall': .799999}, {'precision': .369999}, {'f1_score': .50},
])
def test_just_outside_boundary_fails(changes):
    candidate = dict(accuracy=.70, precision=.37, recall=.80, f1_score=.51)
    candidate.update(changes)
    assert evaluate_acceptability(load_policy(POLICY), BASE, candidate, EVIDENCE)['status'] == 'not_eligible'


def test_false_evidence_blocks_even_on_boundary():
    candidate = dict(accuracy=.70, precision=.37, recall=.80, f1_score=.51)
    evidence = dict(EVIDENCE, independent_grouped_holdout=False)
    assert evaluate_acceptability(load_policy(POLICY), BASE, candidate, evidence)['status'] == 'not_eligible'
