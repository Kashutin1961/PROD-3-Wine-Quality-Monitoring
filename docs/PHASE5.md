# Этап 5. Запуск Docker Compose и Prometheus

Добавлены `Dockerfile`, `docker-compose.yml`, `.dockerignore` и `monitoring/prometheus.yml`. Контейнерный стек использует уже существующий код API; обученные модели **не входят** в образ и должны находиться в доверенном локальном реестре, подключённом через mount.

## Перед запуском
Проверяются Docker Desktop с WSL integration (или Docker Engine + Compose plugin), наличие `artifacts/registry/active_model.json` и файлов кандидата; порт 8000 освобождается от локального Uvicorn.

```bash
test -f artifacts/registry/active_model.json && echo 'Registry pointer found'
docker version
docker compose version
docker compose config
docker compose up --build -d
docker compose ps
```

После старта выполняются проверки:
```bash
curl -i --show-error http://127.0.0.1:8000/health
curl -i --show-error http://127.0.0.1:8000/metrics
curl -i --show-error http://127.0.0.1:9091/targets
```

На **текущем стенде автора** Prometheus опубликован на порту хоста `9091`, а внутри Docker использует `9090`; старые инструкции этапа с `127.0.0.1:9090` относятся к прежней конфигурации и могут указывать на другой Prometheus. Фактические порты проверяются через `docker compose ps` и `docker compose config`.

PromQL: `up{job="wine_ml_api"}` = 1, `wine_model_ready` = 1, `wine_model_info`, `wine_model_evaluation_score{metric="recall"}`, `sum(wine_prediction_requests_total{result="success"})`, `rate(wine_prediction_requests_total{result="success"}[5m])` и `histogram_quantile(0.95, sum by (le) (rate(wine_prediction_latency_seconds_bucket[5m])))`. Последние показатели требуют трафика и нескольких циклов сбора (обычно около 15 секунд между scrape в этом стенде).

## Если что-то не работает
```bash
docker compose logs --tail=100 ml_api
docker compose logs --tail=100 prometheus
docker compose ps
```
- API падает: проверить указатель, SHA-256, совместимость scikit-learn и read-only mount.
- Target DOWN: внутри Docker использовать `ml_api:8000`, не `localhost:8000`.
- Порт занят: проверить сервисы на 8000/9091 и старый Prometheus на 9090.
- WSL/OneDrive: при проблемах bind mount перенести рабочую копию в Linux-файловую систему WSL.
- Нет счётчика: отправить запрос на предсказание и дождаться scrape; счётчики API сбрасываются после рестарта, временные ряды Prometheus остаются в volume.

Остановка без удаления истории:
```bash
docker compose down
```
Команда `docker compose down -v` не используется, если требуется сохранить volume Prometheus. Это локальный учебный стек без TLS и production-hardening.
