import json
import pandas as pd
import pytest
from src.data_preparation import prepare_versioned_dataset
from src.data_split import split_versioned_dataset
from src.train import train_candidate_v2
from src.evaluate import evaluate_candidate_v2
from src.validation import FEATURE_COLUMNS

@pytest.fixture
def candidate(tmp_path):
    n = 60
    df = pd.DataFrame({c: [float(i + j / 100) for j in range(n)] for i,c in enumerate(FEATURE_COLUMNS)})
    df['quality'] = [7 if j % 4 == 0 else 5 for j in range(n)]
    raw=tmp_path/'raw.csv';df.to_csv(raw,sep=';',index=False)
    target=tmp_path/'target.json'
    target.write_text(json.dumps({'target_version':'target_v1','source_column':'quality','operator':'>=',
        'threshold':7,'positive_class':1,'negative_class':0,'positive_label':'good wine','negative_label':'bad wine'}))
    history=tmp_path/'history';prepare_versioned_dataset(raw,'dataset_v2',target,history)
    split_versioned_dataset('dataset_v2','grouped_v2',history)
    preset=tmp_path/'preset.json';preset.write_text(json.dumps({'preset_id':'optimized_rbf_v3',
        'target_version':'target_v1','model_type':'SVC','training_strategy':'batch',
        'preprocessing':{'scaler':'StandardScaler'},
        'hyperparameters':{'kernel':'rbf','C':1.0,'gamma':0.1,'class_weight':'balanced'}}))
    run=tmp_path/'run';train_candidate_v2('dataset_v2','grouped_v2',preset,run,'model_v3',history)
    return history,run

def test_evaluation_once(candidate):
    history,run=candidate
    result=evaluate_candidate_v2('dataset_v2','grouped_v2',run,history)
    assert result['metadata_schema_version']==2 and result['status']=='candidate_evaluated'
    assert result['evaluation_rows'] > 0
    assert (run/'evaluation_metrics.json').exists()
    with pytest.raises(FileExistsError):
        evaluate_candidate_v2('dataset_v2','grouped_v2',run,history)

def test_wrong_split_rejected(candidate):
    history,run=candidate
    with pytest.raises((ValueError,FileNotFoundError)):
        evaluate_candidate_v2('dataset_v2','grouped_v3',run,history)
    assert not (run/'evaluation_metrics.json').exists()

def test_corrupt_model_rejected(candidate):
    history,run=candidate
    with (run/'model.joblib').open('ab') as f: f.write(b'corrupt')
    with pytest.raises(ValueError,match='Контрольная сумма модели'):
        evaluate_candidate_v2('dataset_v2','grouped_v2',run,history)
    assert not (run/'evaluation_metrics.json').exists()
