import json
import pytest
from src.compare_candidates import load_acceptance_policy, validate_acceptance_policy


def test_policy_valid(tmp_path):
    p = {'policy_id':'candidate_acceptance_v1', 'primary_metric':'f1_score',
         'min_f1_gain':0.02, 'min_recall':0.5, 'min_precision':0.3,
         'require_manual_approval':True,
         'evaluation_protocol':{'method':'nested_grouped_cv','outer_folds':5,
                                'inner_folds':3,'random_state':42}}
    path = tmp_path / 'policy.json'
    path.write_text(json.dumps(p))
    assert load_acceptance_policy(path)['policy_id'] == 'candidate_acceptance_v1'


@pytest.mark.parametrize('field,value', [
    ('min_recall', -0.1), ('min_precision', 1.5),
    ('min_f1_gain', True), ('require_manual_approval', False),
    ('primary_metric', 'accuracy')
])
def test_invalid_policy_rejected(field, value):
    p = {'policy_id':'candidate_acceptance_v1', 'primary_metric':'f1_score',
         'min_f1_gain':0.02, 'min_recall':0.5, 'min_precision':0.3,
         'require_manual_approval':True,
         'evaluation_protocol':{'method':'nested_grouped_cv','outer_folds':5,
                                'inner_folds':3,'random_state':42}}
    p[field] = value
    with pytest.raises(ValueError):
        validate_acceptance_policy(p)
