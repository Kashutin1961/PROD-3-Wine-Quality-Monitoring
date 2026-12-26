import hashlib
import json
import numpy as np
import pandas as pd
import joblib
import pytest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from src.validation import FEATURE_COLUMNS, LABEL_COLUMN
from src.final_evaluate import final_evaluate


def fixture(tmp_path):
    rng = np.random.default_rng(12)
    X = pd.DataFrame(rng.normal(size=(60, 11)), columns=FEATURE_COLUMNS)
    y = pd.Series([0, 1] * 30, name=LABEL_COLUMN)
    model = make_pipeline(StandardScaler(), SVC(kernel='rbf', C=10, gamma=0.01))
    model.fit(X.iloc[:40], y.iloc[:40])
    run, split = tmp_path / 'run', tmp_path / 'splits'
    run.mkdir(); split.mkdir()
    joblib.dump(model, run / 'model.joblib')
    (run / 'training_metadata.json').write_text(json.dumps({
        'model_version':'model_v2','preset_version':'model_v2_optimized_preset',
        'dataset_version':'dataset_v1','split_version':'grouped_v1',
        'source_sha256':'fixture','status':'candidate','model_artifact':'model.joblib',
        'model_artifact_sha256':hashlib.sha256((run / 'model.joblib').read_bytes()).hexdigest()}))
    (run / 'evaluation_metrics.json').write_text(json.dumps({
        'model_version':'model_v2','preset_version':'model_v2_optimized_preset',
        'dataset_version':'dataset_v1','split_version':'grouped_v1','status':'screening_only'}))
    X.iloc[40:].to_parquet(split / 'X_test.parquet')
    y.iloc[40:].to_frame().to_parquet(split / 'y_test.parquet')
    (split / 'metadata.json').write_text(json.dumps({
        'dataset_version':'dataset_v1','split_version':'grouped_v1','source_sha256':'fixture',
        'split_strategy':'grouped','test_rows':20,'test_positive':10}))
    comparison = tmp_path / 'comparison.json'
    comparison.write_text(json.dumps({
        'report_type':'nested_grouped_cv_strategy_comparison',
        'dataset_version':'dataset_v1','split_version':'grouped_v1','source_sha256':'fixture',
        'recommendation':'eligible_for_manual_review','promotion_performed':False,
        'acceptance_policy_id':'candidate_acceptance_v1',
        'acceptance_policy':{'policy_id':'candidate_acceptance_v1'}}))
    return run, split, comparison


def test_final_evaluation_preserves_screening(tmp_path):
    run, split, comparison = fixture(tmp_path)
    out = tmp_path / 'final'
    result = final_evaluate(run, split, comparison, out)
    assert result['status'] == 'candidate_evaluated'
    assert result['promotion_performed'] is False
    assert (out / 'screening_metrics.json').exists()
    assert json.loads((run / 'evaluation_metrics.json').read_text())['status'] == 'screening_only'
    assert (out / 'evaluation_metrics.json').exists()
    with pytest.raises(FileExistsError):
        final_evaluate(run, split, comparison, out)


def test_reject_failed_selection(tmp_path):
    run, split, comparison = fixture(tmp_path)
    report = json.loads(comparison.read_text())
    report['recommendation'] = 'retain_baseline_for_now'
    comparison.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='eligibility'):
        final_evaluate(run, split, comparison, tmp_path / 'final')


def test_reject_modified_model(tmp_path):
    run, split, comparison = fixture(tmp_path)
    with (run / 'model.joblib').open('ab') as stream:
        stream.write(b'tamper')
    with pytest.raises(ValueError, match='checksum'):
        final_evaluate(run, split, comparison, tmp_path / 'final')
