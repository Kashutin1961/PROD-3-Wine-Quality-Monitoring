# Групповое разбиение: снижение риска утечки

Обновлён `src/data_split.py`, чтобы одинаковые векторы признаков не оказывались одновременно в обучении и тесте, даже если у них разные метки. Для этого используется `StratifiedGroupKFold`: он стремится сохранить баланс классов, но не гарантирует ровно 80/20 по строкам.

Историческая проверка:
```bash
python -m pytest -q tests/test_validation.py tests/test_data_preparation.py
python -m src.data_split --strategy grouped
cat data/splits/metadata.json
```

Воспроизведение исторического случайного разбиения через `--strategy historical` возможно, но оно допускает утечку точных повторов и не подходит для доверенной итоговой оценки.

В проверенном v2-запуске получено 1280 строк train и 319 test при `dataset_v1` / `grouped_v1`:
```bash
python -m src.data_split --dataset-version dataset_v1 --split-version grouped_v1 --history-root /tmp/prod3_first_run_v2
```

**Ограничение:** группировка по точным признакам не устраняет близкие дубликаты, временную утечку или зависимые наблюдения. Тест не используется для подбора гиперпараметров.
