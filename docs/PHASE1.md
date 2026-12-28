# Этап 1. Подготовка основы данных

На первом этапе добавлены `src/validation.py`, `src/data_preparation.py`, `src/data_split.py`, `tests/test_validation.py` и `tests/test_data_preparation.py`. Проверка исходной схемы, подготовка признаков и создание train/test выделены в отдельные этапы, чтобы не смешивать их с обучением модели.

Историческая последовательность проверки:
```bash
python -m pytest -q tests/test_validation.py tests/test_data_preparation.py
python -m src.data_preparation
python -m src.data_split
```

Она создавала `data/processed/features.parquet`, `labels.parquet`, метаданные и `data/splits/{X_train,X_test,y_train,y_test}.parquet`. Порог бинарной цели равен 7, seed равен 42, доля теста около 20%. `StandardScaler` намеренно оставлен внутри обучающего pipeline, чтобы не обучать его на тесте.

В исходных данных есть точные повторы: они учитываются, но не удаляются без явного указания на это. Исторический случайный stratified split мог переносить одинаковые признаки между train и test, поэтому далее был выполнен переход к групповому разбиению.

**Для нового запуска:** вместо этих команд по умолчанию используется согласованный v2-конвейер с `--dataset-version`, `--target-config config/targets/target_v1.json` и `--history-root`, описанный в основном руководстве. Старые выходные файлы не перезаписываются.
