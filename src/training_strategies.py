"""Replaceable estimator construction. No estimator is fitted here."""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_model(preset: dict):
    """Build an unfitted model from a validated preset.

    Future strategies can be registered here without changing train.py.
    """
    if preset.get('training_strategy') != 'batch':
        raise ValueError('Only batch training is implemented in Phase 2')
    if preset.get('model_type') != 'SVC':
        raise ValueError('Unsupported model_type')
    if preset.get('preprocessing', {}).get('scaler') != 'StandardScaler':
        raise ValueError('Unsupported preprocessing')
    params = preset.get('hyperparameters', {})
    if not {'kernel', 'C', 'gamma'} <= set(params) or not set(params) <= {'kernel', 'C', 'gamma', 'class_weight'}:
        raise ValueError('SVC preset must define kernel, C, gamma')
    if params['kernel'] != 'rbf' or not isinstance(params['C'], (int, float)) or params['C'] <= 0:
        raise ValueError('Invalid baseline SVC parameters')
    if not isinstance(params['gamma'], (int, float)) or params['gamma'] <= 0:
        raise ValueError('gamma must be positive')
    if params.get('class_weight') not in (None, 'balanced'):
        raise ValueError('Unsupported class_weight')
    return Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', SVC(**params)),
    ])
