"""No live network: verify dynamic registry identity and metrics, including prediction."""
import io
import json

import pytest
from scripts import smoke_check as smoke


@pytest.fixture
def registry(tmp_path):
    pointer = dict(model_version='model_v9', dataset_version='dataset_v3', preset_version='preset_v7')
    folder = tmp_path / 'candidates' / pointer['model_version']
    folder.mkdir(parents=True)
    (tmp_path / 'active_model.json').write_text(json.dumps(pointer))
    (folder / 'evaluation_metrics.json').write_text(json.dumps(dict(accuracy=.8, precision=.7, recall=.9, f1_score=.78)))
    return tmp_path, pointer


class Response(io.BytesIO):
    status = 200


def test_dynamic_smoke(registry, monkeypatch):
    root, pointer = registry
    calls = []
    def get_json(url, payload=None):
        calls.append((url, payload))
        if url.endswith('/health'):
            return dict(status='ok', model_version='model_v9')
        return dict(model_version='model_v9', prediction=1, label='good wine')
    def query(expression, prom):
        if expression.startswith('wine_model_info'):
            return [dict(metric=pointer, value=[0,'1'])]
        for metric, value in dict(accuracy=.8, precision=.7, recall=.9, f1_score=.78).items():
            if f'metric="{metric}"' in expression:
                return [dict(value=[0, str(value)])]
        return [dict(value=[0,'1'])]
    monkeypatch.setattr(smoke, 'get_json', get_json)
    monkeypatch.setattr(smoke, 'query', query)
    monkeypatch.setattr(smoke.urllib.request, 'urlopen', lambda *a, **kw: Response(b'wine_model_ready 1.0\nwine_model_info'))
    smoke.run_checks(root, 'model_v9', wait_seconds=0)
    assert calls[-1][0].endswith('/predict') and calls[-1][1] == smoke.SAMPLE


def test_stale_api_or_wrong_expected_model(registry, monkeypatch):
    root, _ = registry
    with pytest.raises(AssertionError, match='expected model_v2'):
        smoke.run_checks(root, 'model_v2', wait_seconds=0)
    monkeypatch.setattr(smoke, 'get_json', lambda *a: dict(status='ok', model_version='model_v2'))
    with pytest.raises(AssertionError, match='Unexpected /health'):
        smoke.run_checks(root, wait_seconds=0)
