"""Verify the selected model against FastAPI and Prometheus; prediction adds a request metric."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request

API = "http://127.0.0.1:8000"
PROM = "http://127.0.0.1:9091"
SAMPLE = {"fixed acidity": 7.4, "volatile acidity": .7, "citric acid": 0.,
          "residual sugar": 1.9, "chlorides": .076, "free sulfur dioxide": 11.,
          "total sulfur dioxide": 34., "density": .9978, "pH": 3.51,
          "sulphates": .56, "alcohol": 9.4}


def get_json(url, payload=None):
    request = url if payload is None else urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {url}")
        return json.load(response)


def query(expression, prom=PROM):
    url = prom.rstrip("/") + "/api/v1/query?" + urllib.parse.urlencode({"query": expression})
    payload = get_json(url)
    if payload.get("status") != "success":
        raise RuntimeError(f"Prometheus query failed: {expression}: {payload}")
    return payload["data"]["result"]


def check_metric(expression, expected, prom=PROM):
    series = query(expression, prom)
    if len(series) != 1 or not math.isclose(float(series[0]["value"][1]), expected, abs_tol=1e-9):
        raise AssertionError(f"{expression}: expected {expected}, got {series}")
    print("PASS", expression, "=", expected)


def run_checks(registry, expected_model=None, api=API, prom=PROM, wait_seconds=45):
    registry = Path(registry)
    pointer = json.loads((registry / "active_model.json").read_text(encoding="utf-8"))
    model_id = pointer["model_version"]
    if expected_model is not None and model_id != expected_model:
        raise AssertionError(f"Registry has {model_id}, expected {expected_model}")
    if not isinstance(model_id, str) or not model_id or not model_id[0].isalnum() or not all(c.isascii() and (c.isalnum() or c in "_.-") for c in model_id):
        raise ValueError("Invalid registry model ID")
    evaluation = json.loads((registry / "candidates" / model_id / "evaluation_metrics.json").read_text(encoding="utf-8"))
    api = api.rstrip("/")
    health = get_json(api + "/health")
    if health.get("status") != "ok" or health.get("model_version") != model_id:
        raise AssertionError(f"Unexpected /health: {health}")
    print("PASS /health:", health)
    prediction = get_json(api + "/predict", SAMPLE)
    if (prediction.get("model_version") != model_id or type(prediction.get("prediction")) is not int
            or prediction["prediction"] not in (0, 1)
            or prediction.get("label") != ("good wine" if prediction["prediction"] else "bad wine")):
        raise AssertionError(f"Unexpected /predict: {prediction}")
    print("PASS /predict:", prediction)
    with urllib.request.urlopen(api + "/metrics", timeout=10) as response:
        metrics = response.read().decode("utf-8")
    if "wine_model_ready 1.0" not in metrics or "wine_model_info" not in metrics:
        raise AssertionError("Expected API metrics missing")
    print("PASS /metrics")
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            check_metric('up{job="wine_ml_api"}', 1.0, prom)
            check_metric('wine_model_ready{job="wine_ml_api"}', 1.0, prom)
            series = query('wine_model_info{job="wine_ml_api"}', prom)
            # Ignore inactive/zero series, but reject more than one active identity.
            active = [item for item in series if float(item["value"][1]) == 1.0]
            if len(active) != 1 or any(active[0]["metric"].get(k) != pointer[k]
                                       for k in ("model_version", "dataset_version", "preset_version")):
                raise AssertionError(f"Prometheus model identity mismatch: {series}")
            for metric in ("accuracy", "precision", "recall", "f1_score"):
                check_metric(f'wine_model_evaluation_score{{job="wine_ml_api",metric="{metric}"}}',
                             float(evaluation[metric]), prom)
            break
        except (AssertionError, RuntimeError, OSError, ValueError, KeyError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(min(2, max(0, deadline - time.monotonic())))
    print("PASS: registry, API, prediction and Prometheus for", model_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=Path("artifacts/registry"))
    parser.add_argument("--expected-model")
    parser.add_argument("--api", default=API)
    parser.add_argument("--prometheus", default=PROM)
    parser.add_argument("--wait-seconds", type=float, default=45)
    args = parser.parse_args()
    if not math.isfinite(args.wait_seconds) or args.wait_seconds < 0:
        parser.error("--wait-seconds must be finite and nonnegative")
    run_checks(args.registry, args.expected_model, args.api, args.prometheus, args.wait_seconds)


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, RuntimeError, OSError, ValueError, KeyError) as exc:
        print("FAIL:", exc, file=sys.stderr)
        sys.exit(1)
