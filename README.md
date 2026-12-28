# PROD-3: мониторинг качества модели классификации вина

**Автор:** Евгений Кашутин  
**Репозиторий:** [Kashutin1961/PROD-3-Wine-Quality-Monitoring](https://github.com/Kashutin1961/PROD-3-Wine-Quality-Monitoring)
**Статус:** учебный, локальный, не защищённый публичный production-сервис.

## О проекте

Проект вырос из учебной работы **DS-ADD-4-Wine-Quality-SVM**. Исследовательский прототип с RBF SVM был дополнен воспроизводимой подготовкой данных, независимым версионированием датасета, пресета и модели, регистрацией кандидатов, ручным управлением активной моделью и мониторингом API.

В системе разделены два процесса:

1. **Подготовка кандидата:** CSV → валидация → версия датасета → групповое разбиение → обучение → оценка → регистрационный снимок → реестр.
2. **Эксплуатация:** проверенный указатель `active_model.json` → загрузка модели в FastAPI → предсказания → Prometheus → Grafana.

Обучение и регистрация не переключают работающую модель автоматически. Для первоначальной активации в пустом реестре предусмотрена отдельная операция `bootstrap` с явным подтверждением. Продвижение и откат зарегистрированных кандидатов, в том числе со схемой метаданных v2, выполняются оператором с явным подтверждением; при отсутствии подтверждённой сопоставимой оценки или при невыполнении критериев качества дополнительно требуется `--force`. Технические проверки обязательны. Ручное редактирование указателя не является допустимым обходом.

## Данные и архитектура

Исходный файл `data/winequality-red.csv` содержит **1599** наблюдений и **11** числовых физико-химических признаков. Бинарная цель: `quality >= 7` соответствует классу 1 (217 наблюдений), иначе класс 0. В исходном наборе обнаружены **240** дублирующихся строк. SHA-256 исходного CSV:

`4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e`

Для версии `dataset_v1` применено групповое разбиение `grouped_v1`: **1280** строк train (174 положительных) и **319** строк test (43 положительных). Группировка по совпадающим признакам уменьшает риск утечки точных повторов, но не исключает все возможные зависимости между наблюдениями.

| Компонент | Реализация | Назначение |
|---|---|---|
| Проверка и подготовка | `src/validation.py`, `src/data_preparation.py`, `src/data_split.py` | Контракты данных, Parquet, grouped split |
| Обучение и оценка | `src/training_strategies.py`, `src/train.py`, `src/optimize.py`, `src/evaluate.py`, `src/final_evaluate.py` | RBF SVM, CV, обучение и оценка кандидатов |
| Реестр | `src/model_registry.py` | Регистрация, SHA-256, журнал, `bootstrap`, ручное продвижение и откат |
| Политика продвижения | `src/promotion_policy.py`, `src/model_loading.py` | Проверка доказательств, ручное исключение по качеству, технический preflight |
| API | `api/main.py` | `/health`, `/predict`, `/metrics` |
| Мониторинг | `monitoring/prometheus.yml`, `monitoring/grafana/wine_quality_dashboard.json` | Сбор и отображение метрик |
| Контейнеры | `Dockerfile`, `docker-compose.yml` | Локальный API и Prometheus |
| Проверки | `tests/` | Регрессионные тесты |

Идентификаторы **`dataset_version`**, **`preset_version`** и **`model_version`** независимы. Пресет определяет алгоритм и параметры, версия модели идентифицирует конкретный результат обучения. `StandardScaler` обучается внутри pipeline только на train-части. Стратегия обучения вынесена отдельно, чтобы в дальнейшем можно было заменить алгоритм без переписывания API и реестра.

## Результаты моделей

| Метрика на отложенном тесте | `model_v1` (историческая) | `model_v2` (активная) | `model_v3` (изолированный эксперимент) |
|---|---:|---:|---:|
| Accuracy | 0.902821 | 0.764890 | 0.902821 |
| Precision | 0.928571 | 0.349057 | 0.928571 |
| Recall | 0.302326 | 0.860465 | 0.302326 |
| F1-score | 0.456140 | 0.496644 | 0.456140 |

- **`model_v1`**: RBF SVM, `C=1`, `gamma=0.1`. Исторический пресет `baseline_rbf_v1` сохранён без изменений. Для воспроизведения через метаданные v2 используется совместимый пресет **`config/presets/baseline_rbf_v2.json`** с `target_version=target_v1`.
- **`model_v2`**: RBF SVM, `C=10`, `gamma=0.01`, `class_weight=balanced`; пресет `model_v2_optimized_preset`. На стенде автора исторически активирована `model_v2`.

- **`model_v3`**: повторное обучение с `baseline_rbf_v2`, схема метаданных 2, `target_v1`, `wine_features_v1`. На изолированном реестре получен тот же SHA-256 файла модели, что и у `model_v1`; совпали и метрики. Это результат воспроизведения базовой модели в конкретном окружении, а не улучшение модели. `model_v3` не зарегистрирована в основном реестре и не развёртывалась на рабочем контейнере.

Выбор `model_v2` отражает приоритет Recall и F1 при заметном снижении Precision и Accuracy. Он не означает превосходства по всем метрикам. Указанные значения получены на **отложенном тесте**, а не на размеченных запросах из эксплуатации.

## Установка

Нужны Linux/WSL2, Git, Python 3.11, Conda (или venv), а для контейнерного запуска Docker Engine/Desktop и Compose v2. В Windows требуется интеграция Docker Desktop с WSL.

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

**Проверенный локальный результат этапа 8:** `147 passed, 1 warning in 42.09s` (28.12.2026 UTC, WSL, Python 3.11). До этапа 8 было зафиксировано 130 успешных тестов. Проверенная реализация этапа 8 — коммит `64c6bda` ветки `feature/manual-model-promotion`; публикация и слияние выполняются после проверки документации. Предупреждение Starlette относится к тестовому клиенту. Запуск `python -m pytest` из корня проекта предпочтительнее `pytest`: он обеспечивает корректный импорт `src` и `api` в использованном окружении.

> Реестр `artifacts/registry/` и файлы `model.joblib` не обязаны входить в Git. Свежий clone без зарегистрированной активной модели не запустит API. Не загружайте `.joblib` из недоверенных источников: `joblib` использует pickle.

## Первый запуск без исторических артефактов

Ниже приведён **проверенный изолированный сценарий**. Он создаёт отдельные данные, модель и реестр в `/tmp/prod3_first_run_v2`, не меняя активную `model_v2` в `artifacts/registry`. Временный каталог может очищаться системой. Команды рассчитаны на отсутствие выходных каталогов: не перезаписывайте уже созданные версии.

### 1. Подготовка данных и split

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

### 2. Обучение и оценка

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

### 3. Снимок и регистрация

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

До первоначальной активации `active` возвращает `null`. Снимок содержит `model.joblib`, `training_metadata.json`, `source_evaluation_metrics.json`, `evaluation_metrics.json`. В режиме v2 `final_evaluate` **не повторяет независимую оценку**, а проверяет и фиксирует уже полученные результаты.

### 4. Первоначальная активация (только учебный реестр)

```bash
python -m src.model_registry \
  --registry /tmp/prod3_first_run_v2/registry \
  bootstrap --model-id model_v1 \
  --reason "Isolated bootstrap test; baseline recall below acceptance threshold" \
  --approve

python -m src.model_registry \
  --registry /tmp/prod3_first_run_v2/registry active
```

`bootstrap` требует явного `--approve`, обоснования длиной не менее 12 символов, проверяет зарегистрированного кандидата и запрещает повторную активацию. Событие `model_bootstrapped` записывается в `model_history.jsonl`. **Recall `model_v1` около 0.30 ниже порога 0.80**: демонстрационный bootstrap не является эксплуатационным одобрением качества.

### 5. Проверка API в отдельном процессе

```bash
WINE_MODEL_REGISTRY=/tmp/prod3_first_run_v2/registry \
  python -m uvicorn api.main:app --host 127.0.0.1 --port 8001
```

В другом терминале:

```bash
curl -i --show-error http://127.0.0.1:8001/health
curl -i --show-error http://127.0.0.1:8001/metrics
curl -i --show-error -X POST http://127.0.0.1:8001/predict \
  -H 'Content-Type: application/json' \
  -d '{"fixed acidity":7.4,"volatile acidity":0.7,"citric acid":0.0,"residual sugar":1.9,"chlorides":0.076,"free sulfur dioxide":11.0,"total sulfur dioxide":34.0,"density":0.9978,"pH":3.51,"sulphates":0.56,"alcohol":9.4}'
```

На тестовом стенде подтверждены HTTP 200 для `/health` и `/predict`, а также `wine_model_ready 1` и `wine_model_info` с `model_v1`. Тела ответов в сохранённом выводе не отображались, поэтому их JSON необходимо проверить отдельно при передаче проекта.

## Docker Compose, Prometheus и Grafana

Контейнерный запуск рассчитан на **существующий доверенный реестр** с активной моделью. Демонстрационный `/tmp`-реестр не подключается к Compose автоматически; его нельзя просто считать заменой основного.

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

На стенде автора Prometheus опубликован на **`127.0.0.1:9091`**, внутри контейнера использует порт **9090**. Фактические порты и имена сервисов проверяются через `docker compose config` и `docker compose ps`. Prometheus собирает `/metrics` у `ml_api:8000`; проверочный запрос: `up{job="wine_ml_api"}` = 1. Страница целей: [http://127.0.0.1:9091/targets](http://127.0.0.1:9091/targets).

Grafana на стенде автора запущена **отдельно** на [http://127.0.0.1:3000](http://127.0.0.1:3000), не входит в Compose. Dashboard импортируется из `monitoring/grafana/wine_quality_dashboard.json`; источник данных имеет имя `PROD3 Prometheus`. Если Grafana запущена в Docker, ей требуется доступ к сети Prometheus. Внутренний URL должен указывать на реальный контейнер/сервис и порт **9090** (например, `http://prod-3-wine-quality-monitoring-prometheus-1:9090` при наличии такого имени), а не на хостовый порт 9091. Сеть проверяется через `docker network ls` и `docker inspect`.

### Что измеряется

- `wine_prediction_requests_total{result="success"}`: число успешных предсказаний.
- `wine_prediction_latency_seconds`: длительность предсказаний; при редких запросах p95 может быть нестабилен.
- `wine_model_ready`: успешно ли загружена активная модель.
- `wine_model_info`: её идентификаторы.
- `wine_model_evaluation_score{metric="recall"}` и другие значения: **исторические held-out оценки**, не текущая точность на запросах.

Проверки готовности и `up` не должны увеличиваться с каждым запросом. Для реального мониторинга качества нужны новые истинные метки, расчёт деградации и дрейфа. Не реализованы полноценные оповещения, аутентификация API, TLS и централизованное управление секретами. Для остановки без удаления volume используется `docker compose down`; `docker compose down -v` удаляет тома, в том числе историю Prometheus.

## Управление версиями и ограничения

- Для нового датасета, split и кандидата создаются **новые идентификаторы**; старые артефакты не перезаписываются.
- Для последующего продвижения v2 приняты критерии: **F1 строго выше активной модели, Recall ≥ 0.80, падение Precision ≤ 0.03**. Даже их выполнение не означает автоматического одобрения.
- `promote` и `rollback` поддерживают зарегистрированные кандидаты v2 и совместимые исторические модели. `--approve` обязателен; при рисках качества требуется `--force`. Откат предназначен для ранее активной модели. `bootstrap` допускается только для первого указателя в пустом реестре.
- Модули контроля, доказательств и аудита проверялись на синтетических данных. Независимая реальная контрольная выборка и внешняя аттестация не представлены. Статус `pending_external_attestation` сам по себе не подтверждает качество; без отдельно проверенной аттестации требуется ручное исключение `--force`.
- Исторические документы этапов `04_*.md` перенесены в `archive/docs/`; актуальные пояснения и инструкции размещаются в `docs/`. Если в старых материалах встречается путь `docs/04_19_ЗАВЕРШЕНИЕ_PROD3_V2.md`, его новый путь: `archive/docs/04_19_ЗАВЕРШЕНИЕ_PROD3_V2.md`.
- Генерируемые данные и модельные артефакты следует хранить вне Git. Для строгой побайтовой воспроизводимости дополнительно фиксируются версии зависимостей и доверенные артефакты.

## Этап 8. Ручное продвижение и откат

После регистрации кандидата и проверки его доверенного происхождения:

```bash
python -m src.model_registry promote --model-id model_v3 \
  --reason "Manual deployment with documented quality exception" --approve --force --operator evgeny
python -m src.model_registry active
docker compose up -d --build ml_api
python scripts/smoke_check.py --expected-model model_v3
```

Пример относится к случаю отсутствия независимой аттестации; команда выполняется только при фактическом решении о замене модели. Для стандартного продвижения без `--force` нужны `--comparison-report PATH --attestation PATH` и выполненная политика качества. При последующем переключении уже обновлённого контейнера достаточно `docker compose restart ml_api`. Откат на ранее активную технически исправную модель также требует `--approve` и, если качество не подтверждено, `--force`.

Подробная процедура, формат аттестации и ограничения: [docs/PHASE8_MANUAL_PROMOTION.md](docs/PHASE8_MANUAL_PROMOTION.md).

### Фактические результаты проверки этапа 8

Проверки выполнены 28.12.2026 UTC (29.12 по московскому времени) в локальном WSL-окружении. Основной реестр был сохранён и сверялся с резервной копией; все экспериментальные переходы выполнены в отдельном реестре.

- 147 регрессионных тестов успешно пройдены; одно предупреждение Starlette о тестовом клиенте.
- Для исторической модели и кандидата `model_v3` со схемой метаданных 2 продвижение без независимых доказательств и без `--force` корректно отклонено; явное ручное продвижение и откат на `model_v2` выполнены успешно.
- В отдельном процессе FastAPI проверены `/health`, `/predict` и `/metrics` для всех трёх моделей, подтверждены идентификаторы и готовность.
- На рабочем стенде пересобран API-контейнер, подтверждено состояние healthy; smoke check с `--expected-model model_v2` прошёл полностью, включая Prometheus, четыре метрики оценки и идентификаторы модели, пресета и датасета. SHA-256 четырёх исходных файлов совпали на хосте и в контейнере. Основной реестр по итогам совпал с резервной копией.
- Grafana работает отдельным контейнером; на предоставленном снимке видны `up=1`, готовность 1, исторические метрики активной `model_v2` и счётчики предсказаний.

Полный протокол, границы проверок и идентификаторы событий: [Этап 8 — проверка реализации](docs/PHASE8_MANUAL_PROMOTION.md#фактическая-проверка-этапа-8).

### Скриншоты инфраструктуры

Снимки фиксируют интерфейсы стенда с действующей `model_v2`; они не являются снимками переключения изолированного реестра. Подробные результаты CLI и smoke check приведены в протоколе этапа 8.

- [FastAPI: проверка готовности и идентификатор модели](screenshots/FastAPI_1.JPG).
- [FastAPI: исходное представление метрик](screenshots/FastAPI_2.JPG).
- [Документация API (ReDoc)](screenshots/Swagger_UI.JPG).
- [Prometheus: запросы метрик и идентификатора](screenshots/Prometheus_1.JPG).
- [Prometheus: цель wine_ml_api в состоянии UP](screenshots/Prometheus_2.JPG).
- [Grafana: дашборд доступности, запросов и исторических оценок](screenshots/Grafana_1.JPG).

## Проверки перед публикацией

```bash
python -m pytest -q
git diff --check
git diff --cached --check
git status --short
git diff --cached --stat
```

Подробная пошаговая эксплуатационная инструкция: `docs/00_PROD-3 Pуководство по развёртыванию и эксплуатации.md`.
