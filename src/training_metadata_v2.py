"""Contract for provenance of opt-in v2 training candidates."""
import hashlib
import json
import re
from pathlib import Path

from src.dataset_registry import verify_dataset
from src.data_split import verify_versioned_split

_VERSION = re.compile(r'[A-Za-z][A-Za-z0-9_]*\Z')


def build_training_provenance(dataset_version: str, split_version: str,
                              preset_path: Path, history_root: Path = Path('data/history')) -> dict:
    """Read-only validation of dataset, split and preset compatibility."""
    dataset = verify_dataset(dataset_version, history_root)
    split = verify_versioned_split(dataset_version, split_version, history_root)
    preset_path = Path(preset_path)
    preset = json.loads(preset_path.read_text(encoding='utf-8'))
    preset_id = preset.get('preset_id')
    if not isinstance(preset_id, str) or not _VERSION.fullmatch(preset_id):
        raise ValueError('Некорректный preset_id')
    if preset.get('target_version') != dataset['target_version']:
        raise ValueError('Несовместимая версия целевой переменной')
    if preset.get('model_type') != 'SVC' or preset.get('training_strategy') != 'batch':
        raise ValueError('В этом контракте поддерживается только пакетное обучение SVC')
    if preset.get('preprocessing', {}).get('scaler') != 'StandardScaler':
        raise ValueError('Ожидается StandardScaler')
    if not isinstance(preset.get('hyperparameters'), dict) or preset['hyperparameters'].get('kernel') != 'rbf':
        raise ValueError('Ожидаются гиперпараметры RBF SVC')
    return {
        'metadata_schema_version': 2,
        'dataset_version': dataset_version,
        'target_version': dataset['target_version'],
        'split_version': split_version,
        'preset_version': preset_id,
        'feature_schema_version': dataset['feature_schema_version'],
        'source_sha256': dataset['source_sha256'],
        'split_artifacts_sha256': dict(split['artifacts_sha256']),
        'preset_sha256': hashlib.sha256(preset_path.read_bytes()).hexdigest(),
        'training_strategy': 'batch',
    }


def validate_training_metadata_v2(metadata: dict, provenance: dict) -> dict:
    """Validate an eventual training_metadata.json before registry insertion."""
    if not isinstance(metadata, dict):
        raise TypeError('Ожидается словарь метаданных')
    for field, expected in provenance.items():
        if metadata.get(field) != expected:
            raise ValueError(f'Несовместимое поле: {field}')
    if metadata.get('metadata_schema_version') != 2:
        raise ValueError('Ожидается схема 2')
    if not isinstance(metadata.get('model_version'), str) or not re.fullmatch(r'model_v[1-9][0-9]*', metadata['model_version']):
        raise ValueError('Некорректный model_version')
    if metadata.get('status') != 'candidate':
        raise ValueError('Модель должна быть кандидатом')
    checksum = metadata.get('model_artifact_sha256')
    if not isinstance(checksum, str) or not re.fullmatch('[0-9a-f]{64}', checksum):
        raise ValueError('Некорректный SHA-256 модели')
    return metadata
