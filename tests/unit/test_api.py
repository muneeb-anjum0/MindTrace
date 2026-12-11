from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from mindtrace.api.dependencies import get_database, get_experiment_service
from mindtrace.api.main import create_app
from mindtrace.config.settings import Settings, get_settings
from mindtrace.experiments.service import ExperimentService
from mindtrace.inference.discovery import fingerprint
from mindtrace.persistence.database import Database, ModelRecord
from mindtrace.persistence.experiment_models import DatasetVersion


@pytest.fixture
def api_client(tmp_path: Path) -> Iterator[tuple[TestClient, Database, Path]]:
    database_url = f"sqlite:///{tmp_path / 'api.db'}"
    project_root = Path(__file__).resolve().parents[2]
    config = Config(str(project_root / "alembic.ini"))
    config.set_main_option("script_location", str(project_root / "migrations"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    database = Database(database_url)

    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"deterministic API test model")
    model_hash = fingerprint(model_path, tmp_path / "cache")
    with database.session() as session:
        session.add(
            ModelRecord(
                id="api-model",
                path=str(model_path.resolve()),
                filename=model_path.name,
                file_size=model_path.stat().st_size,
                architecture="test",
                quantization="Q4",
                parameter_count=None,
                context_length=1024,
                chat_template_available=False,
                compatibility="test",
                fingerprint=f"sha256:{model_hash}",
                is_multimodal_projector=False,
                discovered_at=datetime.now(UTC),
            )
        )
        session.commit()

    settings = Settings(database_url=database_url, model_dirs=[])
    application = create_app()
    application.dependency_overrides[get_database] = lambda: database
    application.dependency_overrides[get_settings] = lambda: settings
    application.dependency_overrides[get_experiment_service] = lambda: ExperimentService(
        database,
        fingerprint_cache_dir=tmp_path / "cache",
    )
    with TestClient(application, base_url="http://127.0.0.1") as client:
        yield client, database, model_path
    application.dependency_overrides.clear()
    database.engine.dispose()


def _specification(name: str = "API test") -> dict[str, Any]:
    return {
        "spec_version": 1,
        "name": name,
        "dataset_id": "core",
        "dataset_version": "1.0.0",
        "case_ids": ["fact-001"],
        "model_ids": ["api-model"],
        "seed": 41,
        "repetitions": 1,
        "max_inference_count": 1,
    }


def test_health_and_paginated_model_discovery(
    api_client: tuple[TestClient, Database, Path],
) -> None:
    client, _database, _model_path = api_client

    health = client.get("/health/live")
    models = client.get("/api/v1/models?offset=0&limit=1")

    assert health.status_code == 200
    assert health.json() == {"application": "alive", "runtime_available": None}
    assert models.status_code == 200
    assert models.json()["total"] == 1
    assert models.json()["items"][0]["id"] == "api-model"
    assert models.headers["x-request-id"]


def test_dataset_validation_and_import(api_client: tuple[TestClient, Database, Path]) -> None:
    client, database, _model_path = api_client
    dataset_line = (
        (Path(__file__).resolve().parents[2] / "datasets" / "seed" / "core-v1.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    request = {
        "dataset_id": "api-dataset",
        "version": "1.0",
        "jsonl": dataset_line,
    }

    validated = client.post("/api/v1/datasets/validate", json=request)
    imported = client.post("/api/v1/datasets/import", json=request)
    listed = client.get("/api/v1/datasets")

    assert validated.status_code == 200
    assert validated.json()["case_count"] == 1
    assert imported.status_code == 201
    assert imported.json()["dataset_id"] == "api-dataset"
    assert any(item["dataset_id"] == "api-dataset" for item in listed.json()["items"])
    with database.session() as session:
        assert session.get(DatasetVersion, ("api-dataset", "1.0")) is not None


def test_idempotent_submission_reuses_experiment_and_rejects_key_conflicts(
    api_client: tuple[TestClient, Database, Path],
) -> None:
    client, _database, _model_path = api_client
    payload = {"specification": _specification()}
    headers = {"Idempotency-Key": "request-1"}

    created = client.post("/api/v1/experiments", json=payload, headers=headers)
    reused = client.post("/api/v1/experiments", json=payload, headers=headers)
    conflict = client.post(
        "/api/v1/experiments",
        json={"specification": _specification("Different request")},
        headers=headers,
    )

    assert created.status_code == 201
    assert reused.status_code == 200
    assert reused.json()["created"] is False
    assert reused.json()["experiment_id"] == created.json()["experiment_id"]
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "idempotency_conflict"


def test_experiment_lifecycle_results_and_export(
    api_client: tuple[TestClient, Database, Path],
) -> None:
    client, _database, _model_path = api_client
    created = client.post(
        "/api/v1/experiments",
        json={"specification": _specification()},
        headers={"Idempotency-Key": "lifecycle-request"},
    )
    experiment_id = created.json()["experiment_id"]

    paused = client.post(f"/api/v1/experiments/{experiment_id}/pause")
    repeated_pause = client.post(f"/api/v1/experiments/{experiment_id}/pause")
    cancelled = client.post(f"/api/v1/experiments/{experiment_id}/cancel")
    reused = client.post(
        "/api/v1/experiments",
        json={"specification": _specification()},
        headers={"Idempotency-Key": "lifecycle-request"},
    )
    results = client.get(f"/api/v1/experiments/{experiment_id}/results")
    exported = client.get(f"/api/v1/experiments/{experiment_id}/export?format=json")

    assert paused.status_code == 200
    assert paused.json()["state"] == "paused"
    assert repeated_pause.status_code == 409
    assert cancelled.status_code == 200
    assert cancelled.json()["state"] == "cancelled"
    assert reused.status_code == 200
    assert reused.json()["state"] == "cancelled"
    assert results.status_code == 200
    assert len(results.json()["items"]) == 1
    assert exported.status_code == 200
    export_document = json.loads(exported.content)
    assert export_document["manifest"]["experiment"]["id"] == experiment_id
    assert len(export_document["results"]) == 1


def test_replay_rejects_modified_model_inputs(
    api_client: tuple[TestClient, Database, Path],
) -> None:
    client, _database, model_path = api_client
    created = client.post(
        "/api/v1/experiments",
        json={"specification": _specification()},
        headers={"Idempotency-Key": "replay-original"},
    )
    experiment_id = created.json()["experiment_id"]
    cancelled = client.post(f"/api/v1/experiments/{experiment_id}/cancel")
    assert cancelled.status_code == 200

    unchanged_replay = client.post(
        f"/api/v1/experiments/{experiment_id}/replay",
        headers={"Idempotency-Key": "replay-new"},
    )
    assert unchanged_replay.status_code == 201
    assert unchanged_replay.json()["created"] is True
    assert unchanged_replay.json()["experiment_id"] != experiment_id

    model_path.write_bytes(b"model changed after experiment planning")
    changed_replay = client.post(
        f"/api/v1/experiments/{experiment_id}/replay",
        headers={"Idempotency-Key": "replay-after-change"},
    )
    assert changed_replay.status_code == 409
    assert changed_replay.json()["error"]["code"] == "replay_not_possible"


def test_request_validation_and_cross_origin_write_are_rejected(
    api_client: tuple[TestClient, Database, Path],
) -> None:
    client, _database, _model_path = api_client

    invalid = client.get("/api/v1/models?limit=0")
    missing_route = client.get("/api/v1/not-found")
    cross_origin = client.post(
        "/api/v1/datasets/validate",
        json={"dataset_id": "x", "version": "1", "jsonl": "{}"},
        headers={"Origin": "https://untrusted.example"},
    )
    oversized = client.post(
        "/api/v1/experiments/plan",
        content=b"x" * (1024 * 1024 + 1),
        headers={"Content-Type": "application/json"},
    )

    assert invalid.status_code == 422
    assert invalid.json()["error"]["code"] == "invalid_request"
    assert missing_route.status_code == 404
    assert missing_route.json()["error"]["code"] == "http_error"
    assert cross_origin.status_code == 403
    assert cross_origin.json()["error"]["code"] == "cross_origin_request"
    assert oversized.status_code == 413
    assert oversized.json()["error"]["code"] == "request_too_large"
