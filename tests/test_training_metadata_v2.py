import pytest
from src.training_metadata_v2 import validate_training_metadata_v2


def test_valid_candidate_contract():
    provenance = {'metadata_schema_version': 2, 'dataset_version': 'dataset_v2',
                  'target_version': 'target_v1', 'split_version': 'grouped_v2',
                  'preset_version': 'optimized_rbf_v3', 'feature_schema_version': 'wine_features_v1'}
    metadata = {**provenance, 'model_version': 'model_v3', 'status': 'candidate',
                'model_artifact_sha256': 'a' * 64}
    assert validate_training_metadata_v2(metadata, provenance) == metadata
    for change in ({'target_version': 'target_v2'}, {'status': 'active'},
                   {'model_artifact_sha256': 'wrong'}, {'model_version': '../model_v3'}):
        with pytest.raises(ValueError):
            validate_training_metadata_v2({**metadata, **change}, provenance)


def test_missing_required_field():
    with pytest.raises(ValueError):
        validate_training_metadata_v2({'model_version': 'model_v3'}, {'metadata_schema_version': 2})
