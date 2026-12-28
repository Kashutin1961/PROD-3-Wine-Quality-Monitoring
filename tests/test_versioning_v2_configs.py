"""Проверки справочных конфигураций контракта v2; без изменения старых файлов."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def test_target_v1():
    data = load("config/targets/target_v1.json")
    assert data["target_version"] == "target_v1"
    assert (data["source_column"], data["operator"], data["threshold"]) == ("quality", ">=", 7)
    assert (data["positive_class"], data["negative_class"]) == (1, 0)


def test_split_v1():
    data = load("config/splits/grouped_v1.json")
    assert data["split_version"] == "grouped_v1"
    assert data["strategy"] == "grouped"
    assert data["test_size"] == 0.2 and data["random_state"] == 42


def test_search_grid_v1():
    data = load("config/search_grids/rbf_grid_v1.json")
    assert data["search_grid_version"] == "rbf_grid_v1"
    assert data["parameters"] == {
        "classifier__C": [0.1, 1.0, 10.0],
        "classifier__gamma": [0.01, 0.1, 1.0],
        "classifier__class_weight": [None, "balanced"],
    }
