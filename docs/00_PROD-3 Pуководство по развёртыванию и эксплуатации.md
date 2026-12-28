# PROD-3. Руководство по развёртыванию и эксплуатации

**Назначение:** локальный учебный стенд Wine Quality Monitoring, не публичный production-сервис. Проверенная ветка разработки этапа 8: `feature/manual-model-promotion`, коммит реализации `64c6bda`. Слияние и публикация выполняются после приёмки. Историческая активная модель автора: `model_v2`; при первом запуске в отдельном реестре используется `model_v1`. Команды выполняются из корня репозитория. Автоматического продвижения нет.

## 1. Архитектура и ограничения

**Контур подготовки:** исходный CSV → версионированный датасет → grouped split → обучение → оценка → регистрационный снимок → регистрация → отдельное решение об активации.

**Контур эксплуатации:** реестр с `active_model.json` → FastAPI (`/health`, `/predict`, `/metrics`) → Prometheus → Grafana. Обучение нового кандидата не должно изменять активную модель.

- `bootstrap` предназначен **только для первого** указателя активной модели, требует `--approve` и обоснования не короче 12 символов, проверяет зарегистрированный артефакт и пишет журнал. Повторный вызов запрещён.
- `promote`/`rollback` разрешены для зарегистрированных технически совместимых кандидатов, включая схему v2. Требуются `--approve` и причина не короче 12 символов. Если качество не подтверждено, необходим дополнительный флаг `--force`. Ручное редактирование JSON не допускается.
- `bootstrap` технически разрешает первую активацию после ручного решения, но **не доказывает соответствие политике качества**. Базовая `model_v1` имеет Recall ≈ 0.3023, ниже порога 0.80. Используйте её активацию только для изолированной демонстрации либо после отдельного формального принятия риска.
- Отчёты `pending_external_attestation` не являются независимой аттестацией. Для продвижения без исключения по качеству нужны независимая контрольная выборка, аудит и отдельная аттестация. В учебном стенде оператор может явно принять риск с `--force`; это не подтверждает качество.
- `joblib` использует pickle. Загружайте только доверенные локально созданные артефакты с проверенной целостностью.

## 2. Требования и получение проекта

Linux/WSL2 Ubuntu, Git, Python 3.11, Conda или venv. Для контейнерного стенда нужны Docker Engine/Desktop и Compose v2; в Windows включите интеграцию Docker Desktop с WSL.

```bash
git clone https://github.com/Kashutin1961/PROD-3-Wine-Quality-Monitoring.git
cd PROD-3-Wine-Quality-Monitoring
git fetch --all --tags
git switch feature/manual-model-promotion  # после публикации ветки; после слияния — main
conda create -n prod3_monitoring python=3.11 -y
conda activate prod3_monitoring
python -m pip install -r requirements.txt
python -m pytest -q
sha256sum data/winequality-red.csv
```

Ожидаемый SHA-256 исходного CSV: `4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e`. При несовпадении **не** называйте источник `dataset_v1`. Наличие ветки и новых файлов в удалённом репозитории следует проверить после публикации изменений; до коммита и push они доступны только локально.

Проверенные локальные результаты этапа 8: **147 passed, 1 warning in 42.09s** (WSL, Python 3.11, предупреждение Starlette о тестовом клиенте). Исторический результат до этапа 8 — 130 успешных тестов. Для импорта `src`/`api` используйте `python -m pytest -q`, а не голый `pytest -q`.

## 3. Первый запуск: полностью изолированный конвейер

Ниже повторяется **фактически проверенный сценарий** с каталогом `/tmp/prod3_first_run_v2`. Он не затрагивает `artifacts/registry` автора. Используйте его только если соответствующие выходные каталоги отсутствуют: операции создания версий и снимков не должны перезаписывать существующие данные. Временный `/tmp` может быть очищен при перезагрузке; для постоянного стенда выберите собственный сохраняемый путь вне Git.

### 3.1 Подготовка и разбиение

```bash
mkdir -p /tmp/prod3_first_run_v2
python -m src.data_preparation \
  --input data/winequality-red.csv \
  --dataset-version dataset_v1 \
  --target-config config/targets/target_v1.json \
  --history-root /tmp/prod3_first_run_v2

python -m src.data_split \
  --dataset-version dataset_v1 \
  --split-version grouped_v1 \
  --history-root /tmp/prod3_first_run_v2
```

Проверено: 1599 строк, 217 положительных при `quality >= 7`, 240 повторов в исходном CSV; grouped split: 1280 train (174 положительных), 319 test (43 положительных). Использовать устаревший режим `--input ... --strategy grouped` совместно с обучением v2 нельзя: его метаданные не удовлетворяют контракту обучения.

### 3.2 Обучение и оценка

```bash
python -m src.train \
  --dataset-version dataset_v1 \
  --split-version grouped_v1 \
  --model-version model_v1 \
  --preset config/presets/baseline_rbf_v2.json \
  --run-dir /tmp/prod3_first_run_v2/model_v1_run \
  --history-root /tmp/prod3_first_run_v2

python -m src.evaluate \
  --dataset-version dataset_v1 \
  --split-version grouped_v1 \
  --run-dir /tmp/prod3_first_run_v2/model_v1_run \
  --history-root /tmp/prod3_first_run_v2
```

`baseline_rbf_v2.json` содержит `target_version: target_v1`, `preset_id: baseline_rbf_v2`, SVC/RBF, `StandardScaler`, `C=1.0`, `gamma=0.1`, стратегию `batch`, порог качества 7. Исторический `baseline_rbf_v1.json` оставлен неизменным; без `target_version` он несовместим с проверкой происхождения v2.

На тесте получено: Accuracy `0.9028213166144201`, Precision `0.9285714285714286`, Recall `0.3023255813953488`, F1 `0.45614035087719296`; матрица ошибок `[[275, 1], [30, 13]]`. Это **held-out** метрики, а не качество на реальных запросах.

### 3.3 Регистрационный снимок и регистрация

```bash
python -m src.final_evaluate \
  --run-dir /tmp/prod3_first_run_v2/model_v1_run \
  --dataset-version dataset_v1 \
  --split-version grouped_v1 \
  --history-root /tmp/prod3_first_run_v2 \
  --output /tmp/prod3_first_run_v2/model_v1_registration

python -m src.model_registry \
  --registry /tmp/prod3_first_run_v2/registry \
  register --source /tmp/prod3_first_run_v2/model_v1_registration

python -m src.model_registry \
  --registry /tmp/prod3_first_run_v2/registry active
```

До активации последняя команда должна вывести `null`. Снимок содержит `model.joblib`, `training_metadata.json`, `source_evaluation_metrics.json`, `evaluation_metrics.json`. `final_evaluate_v2` **не выполняет повторную независимую оценку**, а фиксирует уже проведённую held-out оценку с проверкой контрольных сумм.

### 3.4 Однократная первоначальная активация (только тестовый реестр)

После осознанного ручного решения об исключении для базовой модели:

```bash
python -m src.model_registry \
  --registry /tmp/prod3_first_run_v2/registry \
  bootstrap --model-id model_v1 \
  --reason "Isolated bootstrap test; baseline recall below acceptance threshold" \
  --approve

python -m src.model_registry \
  --registry /tmp/prod3_first_run_v2/registry active

tail -n 2 /tmp/prod3_first_run_v2/registry/model_history.jsonl
```

Ожидаются `activation_type: bootstrap` и событие `model_bootstrapped`. Повторный `bootstrap` должен завершиться `FileExistsError`; без `--approve` должен возникнуть `PermissionError`. **Не** выполняйте этот шаг против действующего `artifacts/registry`.

### 3.5 API и Prometheus

```bash
WINE_MODEL_REGISTRY=/tmp/prod3_first_run_v2/registry \
  uvicorn api.main:app --host 127.0.0.1 --port 8001
```

В другом терминале:

```bash
curl -i --show-error http://127.0.0.1:8001/health
curl -i --show-error http://127.0.0.1:8001/metrics
curl -i --show-error -X POST http://127.0.0.1:8001/predict \
  -H 'Content-Type: application/json' \
  -d '{"fixed acidity":7.4,"volatile acidity":0.7,"citric acid":0.0,"residual sugar":1.9,"chlorides":0.076,"free sulfur dioxide":11.0,"total sulfur dioxide":34.0,"density":0.9978,"pH":3.51,"sulphates":0.56,"alcohol":9.4}'
```

На тестовом стенде подтверждены HTTP 200 для `/health` и `/predict`, `wine_model_ready 1`, `wine_model_info{...model_version="model_v1"...} 1` и метрики held-out оценки. В сохранённом терминальном выводе тела ответов не отображались; при приёмке отдельно проверяйте JSON.

## 4. Работающий стенд с Docker Compose

Для **существующего** реестра с проверенной активной моделью:

```bash
python -m src.model_registry active
docker version
docker compose version
docker compose config
docker compose up --build -d
docker compose ps
curl -i --show-error http://127.0.0.1:8000/health
curl -i --show-error http://127.0.0.1:8000/metrics
```

На стенде автора Prometheus опубликован на `127.0.0.1:9091` (внутри контейнера порт `9090`), цель `wine_ml_api`, запрос `up{job="wine_ml_api"}` должен показывать 1. Проверить `http://127.0.0.1:9091/targets`; при ошибке: `docker compose logs --tail=100 ml_api prometheus`.

**Свежий clone без реестра не запустит API автоматически.** Тестовый реестр в `/tmp` не подключён к Compose сам собой: перед контейнерным запуском нужно отдельно согласовать постоянное расположение артефактов, mount в Compose и переменную `WINE_MODEL_REGISTRY`. Не копируйте указатель вручную и не подменяйте `model_v2` демонстрационной `model_v1`.

Grafana автора запущена отдельно на `127.0.0.1:3000`, не входит в этот Compose. Для нового стенда запустите Grafana отдельно, настройте сетевую доступность Prometheus и импортируйте `monitoring/grafana/wine_quality_dashboard.json`. URL источника данных должен указывать на реальное имя/адрес контейнера Prometheus и **внутренний** порт 9090, если Grafana в Docker-сети. Проверьте сеть через `docker network ls` и `docker inspect`. Порт 9091 относится к хосту, а не к внутреннему адресу контейнера.

### 4.1. Приёмочная проверка обновлённого контейнера

Проверка 28.12.2026 UTC (29.12 по московскому времени) проведена с сохранением уже активной `model_v2`: кандидаты из временного реестра в рабочем контейнере не развёртывались.

```bash
docker compose up -d --build --no-deps ml_api
docker compose ps
# После состояния healthy:
python scripts/smoke_check.py --expected-model model_v2 --wait-seconds 60
diff -u \
  <(sha256sum api/main.py src/model_registry.py src/model_loading.py src/promotion_policy.py) \
  <(docker compose exec -T ml_api sha256sum api/main.py src/model_registry.py src/model_loading.py src/promotion_policy.py)
```

Последняя команда рассчитана на Bash; отсутствие вывода подтверждает совпадение четырёх перечисленных файлов. В фактической проверке все перечисленные команды завершились успешно. Smoke check дополнительно сверил идентификаторы активной модели, датасета и пресета, состояние Prometheus (`up=1`), готовность модели (`wine_model_ready=1`), результат предсказания и исторические оценки. Основной реестр после экспериментов и пересборки совпал по содержимому с предварительной резервной копией (`diff -qr`).

### 4.2. Интерфейсы и визуальные подтверждения

| Интерфейс | Адрес локального стенда | Проверенный материал |
|---|---|---|
| FastAPI, готовность | [127.0.0.1:8000/health](http://127.0.0.1:8000/health) | [JSON status=ok, model_v2](../screenshots/FastAPI_1.JPG) |
| FastAPI, метрики | [127.0.0.1:8000/metrics](http://127.0.0.1:8000/metrics) | [Выдача метрик и счётчиков](../screenshots/FastAPI_2.JPG) |
| Документация API | [Swagger UI](http://127.0.0.1:8000/docs), [ReDoc](http://127.0.0.1:8000/redoc) | [Схема эндпоинтов, снимок ReDoc](../screenshots/Swagger_UI.JPG) |
| Prometheus, запросы | [127.0.0.1:9091/query](http://127.0.0.1:9091/query) | [up, readiness, model_info, оценки](../screenshots/Prometheus_1.JPG) |
| Prometheus, цели | [127.0.0.1:9091/targets](http://127.0.0.1:9091/targets) | [wine_ml_api: 1/1 UP](../screenshots/Prometheus_2.JPG) |
| Grafana | [127.0.0.1:3000](http://127.0.0.1:3000) | [Дашборд активной model_v2](../screenshots/Grafana_1.JPG) |

На Grafana показаны исторические оценки (Accuracy 76.5%, Precision 34.9%, Recall 86.0%, F1 49.7%), а также доступность и готовность по 1, 2 успешных и 0 неуспешных предсказаний в момент снимка. Счётчики могут изменяться после новых запросов и перезапуска. Grafana функционирует как отдельный контейнер `grafana`, а не как сервис данного Compose; конкретная конфигурация источника данных не менялась. Само наличие дашборда не подтверждает измерение текущего качества на размеченных эксплуатационных данных.

## 5. Повторное обучение и контроль качества

1. Зафиксировать источник, лицензию, дату, SHA-256 нового CSV, схему 11 признаков, `quality`, пропуски, повторы и группы.
2. Использовать **новые** `dataset_vN`, `grouped_vN`, `model_vN`, каталог запуска и при необходимости новый пресет. Не перезаписывать старые версии.
3. Выполнить версионированную подготовку, split, train, evaluate и final_evaluate по шаблону раздела 3 с согласованными идентификаторами и `--history-root`.
4. Проверить отсутствие групповой утечки, сопоставимость target/features, SHA-256, результаты независимого контроля и внешней аттестации.
5. Политика v2 для **последующего продвижения**: F1 строго лучше активной модели; Recall ≥ 0.80; падение Precision ≤ 0.03. Даже соблюдение порогов не означает автоматического переключения.
6. Зарегистрировать после ручной проверки, но **не** использовать `bootstrap` для замены активной модели. Для замены используется `promote` с ручным одобрением; без подтверждённого качества требуется `--force`. Подробнее — `docs/PHASE8_MANUAL_PROMOTION.md`.

Ежемесячный обзор данных и событийное переобучение (дрейф, деградация по новым меткам, изменение источника/схемы) являются **рекомендацией**, не встроенным планировщиком. Идея переобучать после накопления ≥20% новых валидных наблюдений требует отдельного согласования, это не установленный оптимальный порог.

### 5.1. Ручное продвижение

Пример для зарегистрированной модели `model_v3` при отсутствии подтверждённого качества (не выполнять без решения оператора):

```bash
python -m src.model_registry promote --model-id model_v3 \
  --reason "Manual deployment with documented quality exception" --approve --force --operator evgeny
python -m src.model_registry active
docker compose up -d --build ml_api
python scripts/smoke_check.py --expected-model model_v3
```

При последующих переключениях уже обновлённого образа достаточно перезапуска `docker compose restart ml_api`. Скрипт сверяет указатель реестра, ответы API и метрики Prometheus, отправляет один запрос предсказания и ожидает обновления метрик. Для продвижения без `--force` предоставляются `--comparison-report` и `--attestation`; формат и условия описаны в `docs/PHASE8_MANUAL_PROMOTION.md`. Успешная замена указателя сама по себе не подтверждает успешное развёртывание API.

## 6. Откат и восстановление

`rollback` использует те же обязательные технические проверки и допускает ранее активированную модель. При отсутствии подтверждённой сопоставимой оценки также нужен `--force`. Для возврата к ранее активной `model_v2` после неудачной замены:

```bash
python -m src.model_registry rollback --model-id model_v2 \
  --reason "Restore previous model after observed regression" --approve --force
docker compose restart ml_api
python scripts/smoke_check.py --expected-model model_v2
```

Если действующий указатель или артефакт повреждены, автоматический обход проверки не предусмотрен; применяется восстановление из доверенной резервной копии. Не редактируйте `active_model.json` вручную. При аварии восстановите доверенную резервную копию реестра по утверждённой процедуре, с журналом изменений и сверкой SHA-256.

## 7. Типовые неисправности

- `pytest -q` не видит `src` или `api`: запускайте `python -m pytest -q` из корня проекта.
- `Missing or incompatible dataset/split version`: использован старый формат разбиения; повторите **в новом каталоге** версионированный конвейер с `--dataset-version`, `--split-version`, `--history-root`.
- `Несовместимая версия целевой переменной`: проверьте `target_version` в пресете и датасете; используйте `baseline_rbf_v2.json`, не редактируя исторический v1.
- `FileExistsError` при запуске: выходной каталог уже существует. Не удаляйте артефакты без проверки.
- `Bootstrap requires --approve`: требуется явное согласование. `Active model already exists; bootstrap is forbidden`: повторная первичная активация запрещена.
- `Quality override requires --force`: проверить предупреждения и доказательства; исключение допускается только по осознанному решению оператора.
- `Model prediction preflight failed`: проверить совместимость модели и окружения, не обходить проверку флагом `--force`.
- `curl -s` ничего не выводит: используйте `curl -i --show-error` и проверьте HTTP-статус, порт и тело JSON.
- API не стартует: проверить реестр, указатель, путь к модели, SHA-256 и Docker mount.
- Prometheus `up=0`: проверить `/metrics`, `monitoring/prometheus.yml`, адрес `ml_api:8000` внутри Compose.
- Grafana `No data`: проверить источник, сеть, порт 9090 внутри контейнера и временной интервал.
- Для обычной остановки `docker compose down`; `docker compose down -v` удаляет volumes, в том числе историю Prometheus.

## 8. Контрольный лист передачи третьему лицу

- [ ] Клонирована **опубликованная** ветка/тег с `baseline_rbf_v2.json` и командой `bootstrap`.
- [ ] Проверены SHA-256 CSV, target config и групповой split.
- [ ] Выполнено `python -m pytest -q`; ориентир этапа 8: 147 passed, 1 warning.
- [ ] На чистом тестовом реестре созданы обученный кандидат, оценка и регистрационный снимок.
- [ ] Зафиксировано ручное решение о bootstrap с учётом низкого Recall; повторная активация отклоняется.
- [ ] Проверены HTTP 200 и JSON `/health`/`/predict`, метрики `/metrics`, Prometheus target и Grafana dashboard.
- [ ] Проверены отказ без подтверждённого качества, принудительное продвижение и откат с техническими проверками и аудитом на изолированном реестре; API после перехода проверен отдельно.
- [ ] Для обычного продвижения без исключения предоставлены достоверная независимая оценка и аттестация, если требуется такой сценарий. На этапе 8 эта ветка проверена синтетическими тестами, но реальная аттестация не проводилась.
- [ ] Проверены smoke check, совпадение исходных файлов контейнера и хоста, сохранность основного реестра; ссылки на снимки и протокол актуальны.
- [ ] Генерируемые модели и реестр не добавлены в Git; архивные документы лежат в `archive/docs/`.
- [ ] Выполнены `git diff --check`, `git diff --cached --check`; финальный коммит и push сделаны только после проверки состава файлов.

**Граница воспроизводимости:** проверенный изолированный конвейер воспроизводит метрики `model_v1`, но не гарантирует побайтовое восстановление исторической активной `model_v2` без доверенных артефактов и отдельной процедуры одобрения. Проверка на действительно новом ПК остаётся отдельным приёмочным шагом.
