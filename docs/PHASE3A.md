# Этап 3A. Локальный реестр моделей

Копии проверенных кандидатов хранятся в `artifacts/registry/candidates/<model_id>/`. При регистрации сверяются метаданные модели, пресета, датасета и split, а также SHA-256 артефакта. Сам реестр не десериализует модель.

```bash
python -m pytest -q tests/test_registry.py tests/test_model_registry_v2.py tests/test_bootstrap_registry.py
python -m src.model_registry --registry /tmp/prod3_first_run_v2/registry active
```

Для схемы v2 сначала создаётся регистрационный снимок с помощью `src.final_evaluate`, затем выполняется его регистрация:
```bash
python -m src.model_registry --registry /tmp/prod3_first_run_v2/registry register --source /tmp/prod3_first_run_v2/model_v1_registration
```

Если активной модели нет, команда `active` возвращает `null`. Для **первой** активации в отдельном учебном реестре используется команда `bootstrap --model-id model_v1 --reason "Isolated first deployment with documented quality exception" --approve`. Она запрещает повторный bootstrap и пишет событие `model_bootstrapped`.

Обычный `promote` для метаданных v2 **заблокирован**, а `rollback` вызывает `promote` и наследует ограничение. Исторические команды `promote model_v1` из раннего этапа нельзя переносить на текущий v2-кандидат. Ручное редактирование `active_model.json` не выполняется.

Реестр рассчитан на одного записывающего пользователя; JSONL-журнал не защищён от злонамеренного изменения. Журнал хранится вне Git, создаются резервные копии; загружаются только доверенные файлы `.joblib`.
