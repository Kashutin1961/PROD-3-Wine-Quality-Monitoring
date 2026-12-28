# Финальная оценка `model_v2`

Для исторического `model_v2` предварительный screening был отделён от единственной итоговой проверки на grouped held-out test. В раннем режиме `src.final_evaluate` проверяет SHA-256 модели, идентичность данных и допуск по nested CV, после чего создаёт отдельный снимок для регистрации, не меняя screening-артефакты.

Исторический запуск (не повторять поверх существующего результата):
```bash
python -m pytest -q tests/test_final_evaluate.py
python -m src.final_evaluate
cat artifacts/runs/model_v2_final_evaluation/evaluation_metrics.json
```

В этом режиме снимок может содержать `model.joblib`, `training_metadata.json`, `screening_metrics.json`, `evaluation_metrics.json`, `candidate_preset.json` (если имеется). В реестр копируются только предусмотренные его контрактом файлы; остальные сохраняются отдельно.

**Для текущей схемы v2:** `final_evaluate_v2` не делает повторный inference, а проверяет ранее выполненную оценку и формирует регистрационный снимок с `source_evaluation_metrics.json`. Команда требует `--dataset-version`, `--split-version`, `--run-dir`, `--history-root` и отдельный `--output`. Пример для `model_v1` приведён в основном руководстве.

Результаты held-out теста не используются для нового подбора гиперпараметров. Файлы `.joblib` загружаются только из доверенного конвейера проекта.
