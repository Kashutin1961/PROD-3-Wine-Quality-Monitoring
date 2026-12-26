# Phase 5: Docker Compose and Prometheus Server

This is an **additive patch** for the existing PROD-3 project. It does not include the Phase 1-4 application code or the trained model. Copy the included files into the repository root, preserving paths. Run all commands from that root in WSL.

## Prerequisites

- Docker Desktop with WSL integration enabled (or Docker Engine + Compose plugin). Verify with `docker version` and `docker compose version`.
- The project already contains `api/main.py`, `src/validation.py`, and `requirements.txt` from Phase 4.
- The local model registry must exist: `artifacts/registry/active_model.json` and `artifacts/registry/candidates/model_v2/model.joblib` plus its metadata and evaluation JSON files. This registry is local, excluded from Git, and **not included** in the Docker image.
- Stop the host Uvicorn process on port 8000 (already done).

## Install the patch

Extract `PROD3_Phase5_Docker_Prometheus.zip` into the repository root, not into a nested folder. It adds `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `monitoring/prometheus.yml`, and this document.

## Launch

```bash
test -f artifacts/registry/active_model.json && echo 'Registry pointer found'
docker version
docker compose version
docker compose config
docker compose up --build -d
docker compose ps
```

Allow roughly 15-30 seconds for the first scrape after startup. Docker Compose waits for the API healthcheck before starting Prometheus.

## Verify

```bash
curl -i http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/metrics | grep '^wine_'
curl -s 'http://127.0.0.1:9090/api/v1/query?query=up%7Bjob%3D%22wine_ml_api%22%7D'
curl -s 'http://127.0.0.1:9090/api/v1/query?query=wine_model_ready'
```

Open Prometheus at http://127.0.0.1:9090/targets and check `wine_ml_api` is **UP**. In the query UI, try:

- `up{job="wine_ml_api"}` (expected 1)
- `wine_model_ready` (expected 1)
- `wine_model_info`
- `wine_model_evaluation_score{metric="recall"}`
- `sum(wine_prediction_requests_total{result="success"})` (appears after a prediction)
- `rate(wine_prediction_requests_total{result="success"}[5m])` (needs multiple scrapes)
- `histogram_quantile(0.95, sum by (le) (rate(wine_prediction_latency_seconds_bucket[5m])))` (needs traffic)

To generate a prediction, use http://127.0.0.1:8000/docs and POST `/predict` with the same valid 11-feature JSON as Phase 4. Note counters reset when the API container restarts; Prometheus retains historical time series in its named volume.

## Troubleshooting

```bash
docker compose logs --tail=100 ml_api
docker compose logs --tail=100 prometheus
docker compose ps
```

- **API exits:** inspect `artifacts/registry/active_model.json` and candidate files. `joblib` artifacts must be trusted, created locally, and compatible with the installed scikit-learn version. The mount is read-only to prevent accidental changes.
- **Target DOWN:** Prometheus must use `ml_api:8000`, not `localhost:8000`, inside Docker. Verify the API healthcheck and logs first.
- **Port already allocated:** check for existing host services on 8000 or 9090.
- **WSL/OneDrive:** the project lives on `/mnt/c/.../OneDrive/...`; Docker bind mounts may be slower or subject to sync/permission issues. If mounting fails, copy the project to the WSL Linux filesystem and retry.
- **No samples for prediction counter:** issue at least one successful prediction, then wait for a scrape.

## Stop and clean up

```bash
docker compose down
```

This preserves the `prometheus_data` volume. **Do not** use `docker compose down -v` unless you intend to delete the Prometheus time-series data.

## Git

```bash
git status --short
git add Dockerfile docker-compose.yml .dockerignore monitoring/prometheus.yml docs/README_PHASE5.md
git diff --cached --stat
git commit -m "Add Docker Compose and Prometheus scraping"
git push origin main
```

Keep `artifacts/registry` excluded from Git. This is a local development configuration: loopback-only host ports, no authentication/TLS, and no production hardening. Grafana comes in Phase 6.
