"""Проверка работающих API и Prometheus без изменения состояния. Только стандартная библиотека Python.

Запуск из корня проекта: python scripts/smoke_check.py
"""
import json
import sys
import urllib.error
import urllib.parse
import urllib.request

API = "http://127.0.0.1:8000"
PROM = "http://127.0.0.1:9091"


def get_json(url):
    with urllib.request.urlopen(url, timeout=10) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {url}")
        return json.load(response)


def query(expression):
    url = PROM + "/api/v1/query?" + urllib.parse.urlencode({"query": expression})
    payload = get_json(url)
    if payload.get("status") != "success":
        raise RuntimeError(f"Prometheus query failed: {expression}: {payload}")
    return payload["data"]["result"]


def check_metric(expression, expected):
    series = query(expression)
    if len(series) != 1 or float(series[0]["value"][1]) != expected:
        raise AssertionError(f"{expression}: expected {expected}, got {series}")
    print("PASS", expression, "=", expected)


def main():
    health = get_json(API + "/health")
    if health.get("status") != "ok" or health.get("model_version") != "model_v2":
        raise AssertionError(f"Неожиданный ответ /health: {health}")
    print("PASS /health:", health)
    with urllib.request.urlopen(API + "/metrics", timeout=10) as response:
        metrics = response.read().decode("utf-8")
    if "wine_model_ready 1.0" not in metrics or "wine_model_info" not in metrics:
        raise AssertionError("Не найдены ожидаемые метрики")
    print("PASS /metrics")
    check_metric('up{job="wine_ml_api"}', 1.0)
    check_metric('wine_model_ready{job="wine_ml_api"}', 1.0)
    model_series = query('wine_model_info{job="wine_ml_api",model_version="model_v2"}')
    if len(model_series) != 1 or model_series[0]["metric"].get("dataset_version") != "dataset_v1":
        raise AssertionError(f"Неверные метаданные модели: {model_series}")
    print("PASS model identity: model_v2 / dataset_v1")
    for metric in ("accuracy", "precision", "recall", "f1_score"):
        result = query(f'wine_model_evaluation_score{{job="wine_ml_api",metric="{metric}"}}')
        if len(result) != 1:
            raise AssertionError(f"Отсутствует оценка: {metric}")
        print("PASS evaluation metric", metric, "=", result[0]["value"][1])
    print("PASS: проверки API/Prometheus этапа 7")


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, RuntimeError, OSError, ValueError, KeyError) as exc:
        print("FAIL:", exc, file=sys.stderr)
        sys.exit(1)
