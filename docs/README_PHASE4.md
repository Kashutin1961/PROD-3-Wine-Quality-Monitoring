# Phase 4: FastAPI and Prometheus instrumentation

Install `api/main.py`, `tests/test_api.py`, and this README into their matching paths in the existing repository.

## Install missing test dependency

`requirements.txt` should include `httpx` for FastAPI's TestClient. `fastapi`, `uvicorn`, `pydantic`, `prometheus-client`, `joblib`, `pandas`, and `scikit-learn` are already required.

```bash
python -m pip install httpx
python -m pytest -q tests/test_api.py
python -m pytest -q tests/
```

## Start locally

Ensure `artifacts/registry/active_model.json` exists and points to the approved `model_v2`, and the candidate artifacts are available. From the project root:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open a second terminal:

```bash
curl http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/metrics | grep '^wine_'
```

Visit `http://127.0.0.1:8000/docs` for the interactive prediction request schema. POST JSON with the 11 original CSV feature names (including spaces). A prediction returns `prediction` (0/1), `label`, and `model_version`.

## Monitoring semantics

- `wine_model_evaluation_score{metric="..."}` is **historical held-out evaluation**, not online accuracy.
- `wine_prediction_requests_total{result="success"}` counts successful inference requests.
- `wine_prediction_latency_seconds` is a histogram of inference endpoint processing time.
- `wine_model_info` identifies the active model using bounded labels.
- `wine_model_ready` indicates startup success.
- Input validation failures return HTTP 422, and are not counted by the prediction success/error counter in this first version.

The model loads once at application startup. After promoting another model, restart the API to load the new active model. Do not expose this local prototype publicly without authentication, rate limiting, and deployment hardening. The model artifact is pickle-based and must come from a trusted source.

The next phase configures Prometheus to scrape `ml_api:8000/metrics` within Docker Compose and Grafana to query Prometheus.
