"""Synthetic-only snapshot tests, using temporary files."""
import json
from pathlib import Path
import pandas as pd
import pytest
from src.validation import FEATURE_COLUMNS
from src.control_dataset import inspect_control, create_control_snapshot


@pytest.fixture
def inputs(tmp_path):
    control = tmp_path / 'proposed.csv'
    rows = []
    for i in range(4):
        values = [7.0 + i * .1, .5, .2, 2.0, .08, 12.0, 35.0, .996, 3.3, .65, 10.0]
        row = dict(zip(FEATURE_COLUMNS, values))
        row.update(label=i % 2, group_id=f'control_{i}')
        rows.append(row)
    pd.DataFrame(rows, columns=list(FEATURE_COLUMNS) + ['label', 'group_id']).to_csv(control, index=False)
    train = tmp_path / 'train.txt'; train.write_text('train_1\ntrain_2\n')
    selection = tmp_path / 'selection.txt'; selection.write_text('select_1\nselect_2\n')
    options = dict(dataset_version='dataset_v3', target_version='target_v1',
                   feature_schema_version='wine_features_v1', split_version='independent_control_v1',
                   source_description='Independent synthetic fixture only',
                   acquired_at_utc='2026-12-27T12:00:00+00:00')
    return control, train, selection, options


def test_snapshot_created_once_and_pending(inputs, tmp_path):
    control, train, selection, opts = inputs
    out = tmp_path / 'snapshot'
    result = create_control_snapshot(control, train, selection, out, **opts)
    assert result['rows'] == 4 and result['positive_rows'] == 2
    assert result['status'] == 'pending_external_attestation'
    assert (out / 'control.csv').is_file()
    assert json.loads((out / 'attestation_template.json').read_text())['independence_approved'] is False
    with pytest.raises(FileExistsError):
        create_control_snapshot(control, train, selection, out, **opts)


def test_overlap_rejected(inputs):
    control, train, selection, opts = inputs
    train.write_text('control_0\n')
    with pytest.raises(ValueError, match='overlap'):
        inspect_control(control, train, selection, **opts)


def test_selection_overlap_rejected(inputs):
    control, train, selection, opts = inputs
    selection.write_text('control_1\n')
    with pytest.raises(ValueError, match='overlap'):
        inspect_control(control, train, selection, **opts)


def test_duplicate_features_in_different_groups_rejected(inputs):
    control, train, selection, opts = inputs
    df = pd.read_csv(control)
    df.loc[1, list(FEATURE_COLUMNS)] = df.loc[0, list(FEATURE_COLUMNS)].to_numpy()
    df.to_csv(control, index=False)
    with pytest.raises(ValueError, match='Identical features'):
        inspect_control(control, train, selection, **opts)


def test_wrong_columns_rejected(inputs):
    control, train, selection, opts = inputs
    df = pd.read_csv(control).drop(columns=['alcohol'])
    df.to_csv(control, index=False)
    with pytest.raises(ValueError, match='11 ordered'):
        inspect_control(control, train, selection, **opts)


def test_bad_label_rejected(inputs):
    control, train, selection, opts = inputs
    df = pd.read_csv(control); df.loc[0, 'label'] = 2; df.to_csv(control, index=False)
    with pytest.raises(ValueError, match='labels'):
        inspect_control(control, train, selection, **opts)


def test_missing_source_provenance_rejected(inputs):
    control, train, selection, opts = inputs
    opts['source_description'] = 'unknown'
    with pytest.raises(ValueError, match='source description'):
        inspect_control(control, train, selection, **opts)


def test_timezone_required(inputs):
    control, train, selection, opts = inputs
    opts['acquired_at_utc'] = '2026-12-27T12:00:00'
    with pytest.raises(ValueError, match='timezone'):
        inspect_control(control, train, selection, **opts)
