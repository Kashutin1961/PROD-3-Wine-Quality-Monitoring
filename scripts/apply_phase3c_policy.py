"""Run once from PROD-3 project root after installing Phase 3C."""
from pathlib import Path
import json

source = Path('src/compare_candidates.py')
if not source.exists():
    raise SystemExit('Install Phase 3C compare_candidates.py first.')
s = source.read_text(encoding='utf-8')
old = """DEFAULT_POLICY = {'primary_metric': 'f1_score', 'min_f1_gain': 0.02,
                  'min_recall': 0.50, 'min_precision': 0.30}
"""
new = '''POLICY_KEYS = {"policy_id", "primary_metric", "min_f1_gain", "min_recall",
               "min_precision", "require_manual_approval", "evaluation_protocol"}
PROTOCOL_KEYS = {"method", "outer_folds", "inner_folds", "random_state"}


def validate_acceptance_policy(policy):
    if not isinstance(policy, dict) or set(policy) != POLICY_KEYS:
        raise ValueError("Missing or unexpected acceptance policy fields")
    if not isinstance(policy["policy_id"], str) or not policy["policy_id"].strip():
        raise ValueError("Invalid policy_id")
    if policy["primary_metric"] != "f1_score":
        raise ValueError("Unsupported primary metric")
    for key in ("min_f1_gain", "min_recall", "min_precision"):
        value = policy[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f"Invalid threshold: {key}")
    if policy["require_manual_approval"] is not True:
        raise ValueError("Manual approval must be required")
    protocol = policy["evaluation_protocol"]
    if not isinstance(protocol, dict) or set(protocol) != PROTOCOL_KEYS:
        raise ValueError("Invalid evaluation protocol fields")
    if protocol["method"] != "nested_grouped_cv":
        raise ValueError("Unsupported evaluation protocol")
    for key in ("outer_folds", "inner_folds"):
        if type(protocol[key]) is not int or protocol[key] < 2:
            raise ValueError(f"Invalid {key}")
    if type(protocol["random_state"]) is not int or protocol["random_state"] < 0:
        raise ValueError("Invalid random_state")
    return policy


def load_acceptance_policy(path="config/candidate_acceptance.json"):
    with Path(path).open(encoding="utf-8") as stream:
        return validate_acceptance_policy(json.load(stream))
'''
old2 = '''    policy = dict(DEFAULT_POLICY if policy is None else policy)
    if policy['primary_metric'] != 'f1_score':
        raise ValueError('Only positive-class F1 is implemented as primary metric')
    for key in ('min_f1_gain', 'min_recall', 'min_precision'):
        if not isinstance(policy[key], (float, int)) or not 0 <= policy[key] <= 1:
            raise ValueError(f'Invalid acceptance threshold: {key}')
    outer = _folds(X, y, outer_folds, seed)
'''
new2 = '''    policy = validate_acceptance_policy(load_acceptance_policy() if policy is None else policy)
    protocol = policy['evaluation_protocol']
    if outer_folds is None:
        outer_folds = protocol['outer_folds']
    if inner_folds is None:
        inner_folds = protocol['inner_folds']
    if seed is None:
        seed = protocol['random_state']
    outer = _folds(X, y, outer_folds, seed)
'''
required = [old, old2, 'outer_folds=5, inner_folds=3,', 'seed=42, policy=None, grid=None):',
            "        'search_grid': grid, 'acceptance_policy': policy,",
            "    parser.add_argument('--outer-folds', type=int, default=5)",
            "    parser.add_argument('--inner-folds', type=int, default=3)",
            '    result = compare(args.splits, args.preset, args.output, args.outer_folds, args.inner_folds)']
if not all(x in s for x in required):
    raise SystemExit('Phase 3C source differs from expected version. No changes made.')
config = Path('config/candidate_acceptance.json')
if config.exists():
    raise SystemExit('Policy JSON already exists. No changes made.')
s = s.replace(old, new).replace(old2, new2)
s = s.replace('outer_folds=5, inner_folds=3,', 'outer_folds=None, inner_folds=None,')
s = s.replace('seed=42, policy=None, grid=None):', 'seed=None, policy=None, grid=None):')
s = s.replace("        'search_grid': grid, 'acceptance_policy': policy,", "        'search_grid': grid, 'acceptance_policy_id': policy['policy_id'],\n        'acceptance_policy': policy,")
s = s.replace("    parser.add_argument('--outer-folds', type=int, default=5)", "    parser.add_argument('--outer-folds', type=int, default=None)")
s = s.replace("    parser.add_argument('--inner-folds', type=int, default=3)", "    parser.add_argument('--inner-folds', type=int, default=None)\n    parser.add_argument('--policy', type=Path, default=Path('config/candidate_acceptance.json'))")
s = s.replace('    result = compare(args.splits, args.preset, args.output, args.outer_folds, args.inner_folds)',
              '    result = compare(args.splits, args.preset, args.output, args.outer_folds, args.inner_folds,\n                     policy=load_acceptance_policy(args.policy))')
compile(s, str(source), 'exec')
policy = {'policy_id':'candidate_acceptance_v1', 'primary_metric':'f1_score',
          'min_f1_gain':0.02, 'min_recall':0.50, 'min_precision':0.30,
          'require_manual_approval':True,
          'evaluation_protocol':{'method':'nested_grouped_cv', 'outer_folds':5,
                                 'inner_folds':3, 'random_state':42}}
source.write_text(s, encoding='utf-8')
config.parent.mkdir(parents=True, exist_ok=True)
config.write_text(json.dumps(policy, indent=2)+'\n', encoding='utf-8')
print('Updated Phase 3C comparison code and created acceptance policy JSON.')
