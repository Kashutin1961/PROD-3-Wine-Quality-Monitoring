"""Regression tests for isolated first-model activation (no real model loading)."""
import hashlib
import json

import pytest

from src.model_registry import (
    bootstrap_model,
    get_active,
    promote_model,
    register_candidate,
)


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _registered_v2(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    payload = b"test-only-model-bytes-never-deserialize"
    (source / "model.joblib").write_bytes(payload)
    model_sha = hashlib.sha256(payload).hexdigest()
    original = source / "source_evaluation_metrics.json"
    _write(original, {"accuracy": 0.9})
    original_sha = hashlib.sha256(original.read_bytes()).hexdigest()
    meta = {
        "metadata_schema_version": 2,
        "model_version": "model_v1",
        "preset_version": "baseline_rbf_v2",
        "dataset_version": "dataset_v1",
        "split_version": "grouped_v1",
        "target_version": "target_v1",
        "feature_schema_version": "wine_features_v1",
        "model_artifact": "model.joblib",
        "model_artifact_sha256": model_sha,
        "preset_sha256": "a" * 64,
        "split_artifacts_sha256": {"X_test.parquet": "b" * 64},
        "status": "candidate",
    }
    metrics = {key: meta[key] for key in (
        "model_version", "preset_version", "dataset_version", "split_version",
        "target_version", "feature_schema_version", "model_artifact_sha256",
        "split_artifacts_sha256",
    )}
    metrics.update(
        metadata_schema_version=2,
        status="candidate_evaluated",
        accuracy=0.9,
        precision=0.8,
        recall=0.3,
        f1_score=0.44,
        registration_review_required=True,
        promotion_performed=False,
        evaluation_source="v2_existing_held_out_grouped_test",
        evaluation_metrics_sha256=original_sha,
    )
    _write(source / "training_metadata.json", meta)
    _write(source / "evaluation_metrics.json", metrics)
    registry = tmp_path / "registry"
    register_candidate(source, registry)
    return registry


def test_bootstrap_requires_explicit_approval(tmp_path):
    registry = _registered_v2(tmp_path)
    with pytest.raises(PermissionError, match="Bootstrap requires --approve"):
        bootstrap_model("model_v1", "Isolated first model approval", registry)
    assert get_active(registry) is None


def test_bootstrap_creates_pointer_and_audit_event(tmp_path):
    registry = _registered_v2(tmp_path)
    pointer = bootstrap_model("model_v1", "Isolated first model approval", registry, approve=True)
    assert pointer["model_version"] == "model_v1"
    assert pointer["activation_type"] == "bootstrap"
    assert get_active(registry) == pointer
    events = [json.loads(line) for line in (registry / "model_history.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [event["event"] for event in events] == ["candidate_registered", "model_bootstrapped"]
    assert events[-1]["previous_model_version"] is None
    assert events[-1]["reason"] == "Isolated first model approval"


def test_repeated_bootstrap_cannot_replace_pointer(tmp_path):
    registry = _registered_v2(tmp_path)
    bootstrap_model("model_v1", "Isolated first model approval", registry, approve=True)
    before = (registry / "active_model.json").read_bytes()
    history = (registry / "model_history.jsonl").read_bytes()
    with pytest.raises(FileExistsError, match="already exists"):
        bootstrap_model("model_v1", "Repeated activation is forbidden", registry, approve=True)
    assert (registry / "active_model.json").read_bytes() == before
    assert (registry / "model_history.jsonl").read_bytes() == history


def test_missing_candidate_rejected(tmp_path):
    registry = tmp_path / "registry"
    registry.mkdir()
    with pytest.raises(FileNotFoundError):
        bootstrap_model("model_v9", "Isolated first model approval", registry, approve=True)
    assert not (registry / "active_model.json").exists()


def test_corrupted_registered_artifact_rejected(tmp_path):
    registry = _registered_v2(tmp_path)
    (registry / "candidates" / "model_v1" / "model.joblib").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        bootstrap_model("model_v1", "Isolated first model approval", registry, approve=True)
    assert not (registry / "active_model.json").exists()


def test_regular_promotion_requires_existing_active_model(tmp_path):
    registry = _registered_v2(tmp_path)
    with pytest.raises(PermissionError, match="use bootstrap"):
        promote_model("model_v1", "Isolated first model approval", registry, approve=True)
    assert get_active(registry) is None


def test_bootstrap_rejects_short_reason(tmp_path):
    registry = _registered_v2(tmp_path)
    with pytest.raises(ValueError, match=r"12\+ characters"):
        bootstrap_model("model_v1", "short", registry, approve=True)
    assert get_active(registry) is None
