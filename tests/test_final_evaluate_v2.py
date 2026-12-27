import json
import pandas as pd
import pytest
from src.validation import FEATURE_COLUMNS
from src.data_preparation import prepare_versioned_dataset
from src.data_split import split_versioned_dataset
from src.train import train_candidate_v2
from src.evaluate import evaluate_candidate_v2
from src.final_evaluate import final_evaluate_v2

@pytest.fixture
def evaluated(tmp_path):
    n=60
    df=pd.DataFrame({c:[float(i+j/100) for j in range(n)] for i,c in enumerate(FEATURE_COLUMNS)})
    df['quality']=[7 if j%4==0 else 5 for j in range(n)]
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
    evaluate_candidate_v2('dataset_v2','grouped_v2',run,history)
    return history,run,tmp_path/'snapshot'

def test_snapshot_once_and_no_promotion(evaluated):
    history,run,out=evaluated
    result=final_evaluate_v2(run,'dataset_v2','grouped_v2',out,history)
    assert result['registration_review_required'] is True
    assert result['promotion_performed'] is False
    assert (out/'source_evaluation_metrics.json').exists()
    assert (out/'model.joblib').read_bytes()==(run/'model.joblib').read_bytes()
    with pytest.raises(FileExistsError):
        final_evaluate_v2(run,'dataset_v2','grouped_v2',out,history)

def test_rejects_tampered_evaluation(evaluated):
    history,run,out=evaluated
    p=run/'evaluation_metrics.json'; m=json.loads(p.read_text());m['target_version']='target_v2';p.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='не соответствует'):
        final_evaluate_v2(run,'dataset_v2','grouped_v2',out,history)
    assert not out.exists()

def test_rejects_wrong_split(evaluated):
    history,run,out=evaluated
    with pytest.raises((FileNotFoundError,ValueError)):
        final_evaluate_v2(run,'dataset_v2','grouped_v3',out,history)
    assert not out.exists()
