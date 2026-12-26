# Phase 6: Grafana Dashboard Integration

This additive patch provides a version-controlled Grafana dashboard JSON for the **existing** Grafana container named `grafana`, already published on host port 3000. It does not create a second Grafana container or modify the Phase 5 Compose stack.

## 1. Connect existing Grafana to the PROD-3 Docker network

Run from WSL:

```bash
docker network ls | grep prod-3-wine-quality-monitoring_default
docker network connect prod-3-wine-quality-monitoring_default grafana
```

If Docker says `endpoint with name grafana already exists`, the connection is already present. This attaches Grafana to the same user-defined bridge network as the dedicated PROD-3 Prometheus service. It does not disconnect Grafana from its current network. If Grafana is recreated, repeat the network-connect command. Do not connect to the *old* Prometheus at host port 9090 by mistake.

Check connectivity (Grafana images may not include curl):

```bash
docker inspect grafana --format '{{json .NetworkSettings.Networks}}'
docker compose ps
```

## 2. Add a dedicated Grafana data source

Open http://127.0.0.1:3000 and log in with your existing Grafana credentials. Go to **Connections > Data sources > Add new data source > Prometheus**.

- Name: `PROD3 Prometheus`
- Prometheus server URL: `http://prometheus:9090`
- Access: Server (if the Grafana version shows an access mode)
- Save & test.

**Why 9090?** The Docker-internal Prometheus service listens on port 9090; `9091` is only the WSL/Windows host publishing port. `http://127.0.0.1:9091` is NOT the right Grafana container data source URL.

If `prometheus` resolves to another container due to a naming conflict, use `docker network inspect prod-3-wine-quality-monitoring_default` to confirm the PROD-3 service identity and use the service's container name `prod-3-wine-quality-monitoring-prometheus-1:9090` instead.

## 3. Import dashboard

In Grafana choose **Dashboards > New > Import**, upload `monitoring/grafana/wine_quality_dashboard.json`, and map the `PROD-3 Prometheus` input to the `PROD3 Prometheus` data source. Save dashboard.

Panels:
- scrape availability (`up`), model readiness, success and error counters
- request rate and p95 prediction latency
- active model metadata (model version, dataset version, preset version)
- four **held-out** evaluation scores (accuracy, precision, recall, F1). These are not live production quality metrics.

## 4. Verify

- `up{job="wine_ml_api"}` = 1; `wine_model_ready` = 1.
- The model info table should contain `model_v2`, `dataset_v1`, and `model_v2_optimized_preset` labels.
- Submit a successful prediction at http://127.0.0.1:8000/docs, wait 15 seconds, then refresh Grafana. The successful-prediction stat should increase.
- Rates and p95 may be empty when traffic is sparse; try several predictions over a few scrapes.

## 5. Git

```bash
git add monitoring/grafana/wine_quality_dashboard.json docs/README_PHASE6.md
git diff --cached --stat
git commit -m "Add Grafana wine quality monitoring dashboard"
git push origin main
```

This setup is for local development. The existing Grafana configuration, authentication, and other data sources remain untouched. Dashboard import is a Grafana UI operation, not an automatic deployment.
