import hashlib
import json
import pytest
from src.model_registry import register_candidate, get_active, promote_model


def _write(path, obj):
    path.write_text(json.dumps(obj), encoding='utf-8')


def test_v2_registration_without_promotion(tmp_path):
    source=tmp_path/'source';source.mkdir()
    model=source/'model.joblib';model.write_bytes(b'trusted-test-placeholder-not-loaded')
    checksum=hashlib.sha256(model.read_bytes()).hexdigest()
    raw=source/'source_evaluation_metrics.json';_write(raw,{'accuracy':0.8})
    raw_sha=hashlib.sha256(raw.read_bytes()).hexdigest()
    meta={'metadata_schema_version':2,'model_version':'model_v3','preset_version':'optimized_rbf_v3',
          'dataset_version':'dataset_v2','split_version':'grouped_v2','target_version':'target_v1',
          'feature_schema_version':'wine_features_v1','model_artifact':'model.joblib',
          'model_artifact_sha256':checksum,'preset_sha256':'a'*64,
          'split_artifacts_sha256':{'X_test.parquet':'b'*64},'status':'candidate'}
    metrics={k:meta[k] for k in ('model_version','preset_version','dataset_version','split_version',
                                 'target_version','feature_schema_version','model_artifact_sha256','split_artifacts_sha256')}
    metrics.update(metadata_schema_version=2,status='candidate_evaluated',accuracy=.8,precision=.7,
                   recall=.6,f1_score=.65,registration_review_required=True,promotion_performed=False,
                   evaluation_source='v2_existing_held_out_grouped_test',evaluation_metrics_sha256=raw_sha)
    _write(source/'training_metadata.json',meta);_write(source/'evaluation_metrics.json',metrics)
    registry=tmp_path/'registry'
    assert register_candidate(source,registry)['status']=='registered_candidate'
    assert get_active(registry) is None
    with pytest.raises(FileExistsError): register_candidate(source,registry)
    with pytest.raises(PermissionError,match='V2 promotion blocked'):
        promote_model('model_v3','Approved after manual review',registry,approve=True)
    assert get_active(registry) is None


def test_v2_tamper_rejected(tmp_path):
    source=tmp_path/'source';source.mkdir()
    _write(source/'training_metadata.json',{'model_version':'model_v3','status':'candidate','metadata_schema_version':2})
    _write(source/'evaluation_metrics.json',{'status':'candidate_evaluated','metadata_schema_version':2})
    with pytest.raises(ValueError):register_candidate(source,tmp_path/'registry')
