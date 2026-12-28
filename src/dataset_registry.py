"""Immutable, opt-in dataset snapshots for PROD-3 metadata schema v2."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.validation import (
    FEATURE_COLUMNS, LABEL_COLUMN, validate_dataset_metadata,
    validate_prepared_data, validate_raw_data, validate_target_config,
)

_VERSION = re.compile(r"dataset_v[1-9][0-9]*\Z")
_FILES = {
    "raw": "raw/winequality-red.csv",
    "features": "processed/features.parquet",
    "labels": "processed/labels.parquet",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _version_name(version: str) -> None:
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise ValueError("Ожидается идентификатор dataset_vN, N >= 1")


def _read_inputs(raw: Path, features: Path, labels: Path, target: dict):
    raw_df = pd.read_csv(raw, sep=";")
    validate_raw_data(raw_df)
    X = pd.read_parquet(features)
    label_frame = pd.read_parquet(labels)
    if list(label_frame.columns) != [LABEL_COLUMN]:
        raise ValueError("Неверная схема labels.parquet")
    y = label_frame[LABEL_COLUMN]
    validate_prepared_data(X, y)
    if len(X) != len(raw_df) or not X.index.equals(raw_df.index) or not y.index.equals(raw_df.index):
        raise ValueError("Индексы или размеры подготовленных данных не совпадают с исходными")
    if not X.equals(raw_df.loc[:, list(FEATURE_COLUMNS)]):
        # Parquet can preserve values with different numeric dtypes.
        import numpy as np
        if not np.array_equal(X.to_numpy(dtype=float), raw_df.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=float)):
            raise ValueError("Подготовленные признаки не совпадают с исходными")
    expected = (raw_df["quality"] >= target["threshold"]).astype(int)
    if not (y.to_numpy(dtype=int) == expected.to_numpy()).all():
        raise ValueError("Метки не соответствуют конфигурации цели")
    return raw_df, y


def register_dataset(
    dataset_version: str,
    raw_path: Path,
    features_path: Path,
    labels_path: Path,
    target_config: dict,
    history_root: Path = Path("data/history"),
    feature_schema_version: str = "wine_features_v1",
) -> Path:
    """Validate and publish a new immutable snapshot. Never overwrites an existing ID."""
    _version_name(dataset_version)
    validate_target_config(target_config)
    if feature_schema_version != "wine_features_v1":
        raise ValueError("Неизвестная версия схемы признаков")
    raw_path, features_path, labels_path = map(Path, (raw_path, features_path, labels_path))
    raw_df, y = _read_inputs(raw_path, features_path, labels_path, target_config)
    history_root = Path(history_root)
    history_root.mkdir(parents=True, exist_ok=True)
    destination = history_root / dataset_version
    # Exclusive lock is required because renaming a directory alone is not a
    # portable no-replace operation. All registry writers use this lock.
    lock = history_root / ("." + dataset_version + ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise FileExistsError(f"Регистрация {dataset_version} уже выполняется") from exc
    os.close(fd)
    staging = None
    try:
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Версия уже существует: {destination}")
        staging = Path(tempfile.mkdtemp(prefix=".dataset-staging-", dir=history_root))
        for source, relative in zip((raw_path, features_path, labels_path), _FILES.values()):
            target_path = staging / relative
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target_path)
        checksums = {key: sha256_file(staging / rel) for key, rel in _FILES.items()}
        metadata = {
            "metadata_schema_version": 2,
            "dataset_version": dataset_version,
            "target_version": target_config["target_version"],
            "feature_schema_version": feature_schema_version,
            "source_sha256": checksums["raw"],
            "target_threshold": target_config["threshold"],
            "feature_columns": list(FEATURE_COLUMNS),
            "rows": len(raw_df),
            "positive_count": int(y.sum()),
            "duplicate_rows_in_raw": int(raw_df.duplicated().sum()),
            "registered_at_utc": datetime.now(timezone.utc).isoformat(),
            "artifacts": {key: {"path": rel, "sha256": checksums[key]} for key, rel in _FILES.items()},
        }
        validate_dataset_metadata(metadata)
        (staging / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        # Verify the staged copies, not just the original inputs.
        _read_inputs(staging / _FILES["raw"], staging / _FILES["features"], staging / _FILES["labels"], target_config)
        if destination.exists():
            raise FileExistsError(f"Версия уже существует: {destination}")
        os.rename(staging, destination)
        staging = None
        return destination
    finally:
        if staging is not None:
            shutil.rmtree(staging)
        lock.unlink(missing_ok=True)


def verify_dataset(dataset_version: str, history_root: Path = Path("data/history")) -> dict:
    """Validate the manifest and checksums of a previously published snapshot."""
    _version_name(dataset_version)
    root = Path(history_root) / dataset_version
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_dataset_metadata(metadata)
    if metadata["dataset_version"] != dataset_version:
        raise ValueError("Идентификатор версии не совпадает с каталогом")
    if set(metadata.get("artifacts", {})) != set(_FILES):
        raise ValueError("Неполный список артефактов")
    for key, relative in _FILES.items():
        item = metadata["artifacts"][key]
        if not isinstance(item, dict) or item.get("path") != relative:
            raise ValueError(f"Неверный путь артефакта: {key}")
        if item.get("sha256") != sha256_file(root / relative):
            raise ValueError(f"Нарушена целостность: {key}")
    if metadata["source_sha256"] != metadata["artifacts"]["raw"]["sha256"]:
        raise ValueError("Контрольная сумма исходного файла не совпадает")
    return metadata
