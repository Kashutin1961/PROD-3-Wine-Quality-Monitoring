# Этап 6. Подключение Grafana

Подготовлен `monitoring/grafana/wine_quality_dashboard.json` для **уже существующего** контейнера Grafana на хостовом порту 3000. Второй контейнер Grafana в Compose не создаётся.

## Сеть и источник данных
Если Grafana работает отдельным контейнером, она подключается к сети PROD-3 после проверки имени сети:
```bash
docker network ls
docker network connect prod-3-wine-quality-monitoring_default grafana
docker inspect grafana --format '{{json .NetworkSettings.Networks}}'
docker compose ps
```

Если соединение уже есть, повторно оно не создаётся. При пересоздании Grafana подключение может понадобиться снова. Для настройки Grafana необходимо открыть `http://127.0.0.1:3000`, затем перейти в **Connections → Data sources → Add new data source → Prometheus**. Имя: `PROD3 Prometheus`.

Внутренний URL источника: `http://prometheus:9090` **только если** это имя действительно указывает на сервис PROD-3 в общей Docker-сети. При конфликте имён необходимо проверить сеть через `docker network inspect` и использовать фактическое имя контейнера, например `http://prod-3-wine-quality-monitoring-prometheus-1:9090`. Порт `9091` предназначен для хоста, не для обращения контейнера к контейнеру.

## Dashboard и проверка
Через **Dashboards → New → Import** загружается `monitoring/grafana/wine_quality_dashboard.json`, выбирается `PROD3 Prometheus` и сохраняется dashboard.

Проверяются доступность scrape (`up`), `wine_model_ready`, счётчики успешных и ошибочных предсказаний, частота запросов, p95 latency, идентификаторы модели и четыре held-out метрики. На историческом стенде ожидаются `model_v2`, `dataset_v1`, `model_v2_optimized_preset`; в изолированном bootstrap-стенде это будет `model_v1` / `baseline_rbf_v2`.

После ручного переключения и перезапуска API ожидаемые идентификаторы берутся из активного указателя, а не фиксируются как `model_v2`. Для проверки используется `python scripts/smoke_check.py --expected-model MODEL_ID` с фактическим идентификатором.

После успешного `POST /predict` необходимо дождаться scrape и обновить dashboard. При редком трафике rate и p95 могут оставаться пустыми, это не обязательно ошибка. Dashboard не измеряет реальную точность без новых истинных меток.

Grafana и её учётные данные остаются отдельными от репозитория. Импорт dashboard выполняется вручную и не является автоматическим деплоем.
