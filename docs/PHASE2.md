# Этап 2. Базовая RBF SVM

Реализованы `src/training_strategies.py`, `src/train.py` и `src/evaluate.py`; добавлен `tests/test_training.py`. Обучение выполняется только на `X_train`/`y_train`, а отложенный тест используется для оценки, не для подбора параметров.

В базовом pipeline вместе сохраняются обученный `StandardScaler` и RBF SVC. Модель после обучения получает статус кандидата, не становится активной сама собой. Каталог запуска защищён от случайной перезаписи.

Исторические команды этапа:
```bash
python -m pytest -q tests/test_validation.py tests/test_data_preparation.py tests/test_training.py
python -m src.train
python -m src.evaluate
```

**Актуальный проверенный путь v2:** выполняется `python -m src.train` с явными `--dataset-version dataset_v1`, `--split-version grouped_v1`, `--model-version model_v1`, `--preset config/presets/baseline_rbf_v2.json`, `--run-dir` и `--history-root`; затем выполняется `src.evaluate` с теми же версиями и каталогом. Исходный пресет v1 оставлен неизменным, потому что ему не хватает `target_version` для v2.

Полученные метрики `model_v1`: Accuracy 0.9028, Precision 0.9286, Recall 0.3023, F1 0.4561. Низкий Recall означает, что эта модель годится для демонстрации первоначального конвейера, но не проходит порог Recall ≥ 0.80. Недоверенные файлы `.joblib` не загружаются.
