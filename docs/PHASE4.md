# Этап 4. Подключение FastAPI и метрик Prometheus

Добавлены `api/main.py` и тесты API. В `requirements.txt` нужен `httpx` для `TestClient`; остальные зависимости включают FastAPI, Uvicorn, Pydantic, prometheus-client, joblib, pandas и scikit-learn.

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests/test_api.py tests/test_api_registry_regression.py
```

Если в доверенном реестре уже есть `active_model.json` и артефакт кандидата, выполняются следующие команды:
```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
curl -i --show-error http://127.0.0.1:8000/health
curl -i --show-error http://127.0.0.1:8000/metrics
```

Для изолированного реестра указываются `WINE_MODEL_REGISTRY=/tmp/prod3_first_run_v2/registry` и порт `8001`. В `/docs` проверяется JSON-схема 11 признаков, в том числе имена с пробелами. `POST /predict` возвращает `prediction` (0/1), `label` и `model_version`.

Что показывают метрики:
- `wine_model_evaluation_score`: **исторические held-out** Accuracy/Precision/Recall/F1, не онлайн-качество.
- `wine_prediction_requests_total{result="success"}`: успешные вызовы предсказания.
- `wine_prediction_latency_seconds`: гистограмма времени обработки.
- `wine_model_info`: идентификаторы активной модели.
- `wine_model_ready`: признак успешной загрузки.

Ошибки входной валидации дают HTTP 422 и в первой версии не увеличивают счётчики успеха/ошибки предсказания. Модель загружается при старте, поэтому после разрешённой смены активного указателя API перезапускается. Прототип не открывается для публичного доступа без аутентификации, ограничений запросов и TLS.
