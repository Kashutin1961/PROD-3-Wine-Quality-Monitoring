import json
from pathlib import Path
import pytest
from src.acceptance_policy import load_policy, evaluate_acceptability

POLICY = Path('config/policies/model_acceptance_v2.json')
BASE = dict(accuracy=.76, precision=.35, recall=.86, f1_score=.49)
NEW = dict(accuracy=.78, precision=.34, recall=.88, f1_score=.51)
EVIDENCE = dict(same_control_dataset=True, independent_grouped_holdout=True,
                compatible_target=True, compatible_feature_schema=True, uncertainty_reviewed=True)


def test_draft_blocks_even_better_candidate():
    p = load_policy(POLICY)
    p.update(status='draft_thresholds_pending', minimum_recall=None, maximum_precision_drop=None)
    result = evaluate_acceptability(p, BASE, NEW, EVIDENCE)
    assert result['status'] == 'not_eligible'
    assert result['thresholds_pending'] and result['promotion_performed'] is False


def test_approved_thresholds_allow_only_manual_review():
    p = load_policy(POLICY)
    p.update(status='approved', minimum_recall=.85, maximum_precision_drop=.02)
    result = evaluate_acceptability(p, BASE, NEW, EVIDENCE)
    assert result['status'] == 'eligible_for_manual_review'
    assert result['promotion_performed'] is False


@pytest.mark.parametrize('change', [
    {'minimum_recall': .90}, {'maximum_precision_drop': .005},
])
def test_threshold_failure(change):
    p = load_policy(POLICY)
    p.update(status='approved', minimum_recall=.85, maximum_precision_drop=.02)
    p.update(change)
    assert evaluate_acceptability(p, BASE, NEW, EVIDENCE)['status'] == 'not_eligible'


@pytest.mark.parametrize('flag', list(EVIDENCE))
def test_missing_safety_evidence_blocks(flag):
    p = load_policy(POLICY)
    p.update(status='approved', minimum_recall=.85, maximum_precision_drop=.02)
    e = dict(EVIDENCE, **{flag: False})
    assert evaluate_acceptability(p, BASE, NEW, e)['status'] == 'not_eligible'


def test_non_finite_metric_rejected():
    with pytest.raises(ValueError):
        evaluate_acceptability(load_policy(POLICY), BASE, dict(NEW, f1_score=float('nan')), EVIDENCE)


def test_approved_without_thresholds_rejected(tmp_path):
    p = load_policy(POLICY)
    p.update(status='approved', minimum_recall=None, maximum_precision_drop=None)
    path = tmp_path / 'policy.json'
    path.write_text(json.dumps(p))
    with pytest.raises(ValueError):
        load_policy(path)


def test_f1_must_improve():
    p = load_policy(POLICY)
    p.update(status='approved', minimum_recall=.85, maximum_precision_drop=.02)
    assert evaluate_acceptability(p, BASE, dict(NEW, f1_score=.49), EVIDENCE)['status'] == 'not_eligible'
