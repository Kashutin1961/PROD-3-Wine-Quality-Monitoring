import json
import pandas as pd
import pytest
from src.data_preparation import prepare_versioned_dataset
from src.data_split import split_versioned_dataset
from src.train import train_candidate_v2
from src.validation import FEATURE_COLUMNS

@pytest.fixture
def setup(tmp_path):
    n = 60
    df = pd.DataFrame({c: [float(i+j/100) for j in range(n)] for i,c in enumerate(FEATURE_COLUMNS)})
    df['quality'] = [7 if j%4 == 0 else 5 for j in range(n)]
    raw = tmp_path/'raw.csv'; df.to_csv(raw,sep=';',index=False)
    target = tmp_path/'target.json'
    target.write_text(json.dumps({'target_version':'target_v1','source_column':'quality','operator':'>=',
        'threshold':7,'positive_class':1,'negative_class':0,'positive_label':'good wine','negative_label':'bad wine'}))
    root = tmp_path/'history'
    prepare_versioned_dataset(raw,'dataset_v2',target,root)
    split_versioned_dataset('dataset_v2','grouped_v2',root)
    preset = tmp_path/'preset.json'
    preset.write_text(json.dumps({'preset_id':'optimized_rbf_v3','target_version':'target_v1',
      'model_type':'SVC','training_strategy':'batch','preprocessing':{'scaler':'StandardScaler'},
      'hyperparameters':{'kernel':'rbf','C':1.0,'gamma':0.1,'class_weight':'balanced'}}))
    return root,preset,tmp_path/'run'

def test_v2_candidate_and_no_overwrite(setup):
    root,preset,run=setup
    result=train_candidate_v2('dataset_v2','grouped_v2',preset,run,'model_v3',root)
    assert result['metadata_schema_version']==2
    assert result['target_version']=='target_v1'
    assert result['status']=='candidate'
    assert (run/'model.joblib').exists()
    with pytest.raises(FileExistsError):
        train_candidate_v2('dataset_v2','grouped_v2',preset,run,'model_v3',root)

def test_mismatched_target_fails_without_run(setup):
    root,preset,run=setup
    config=json.loads(preset.read_text()); config['target_version']='target_v2'
    preset.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='целевой'):
        train_candidate_v2('dataset_v2','grouped_v2',preset,run,'model_v3',root)
    assert not run.exists()
