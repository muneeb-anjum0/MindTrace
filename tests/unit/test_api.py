from __future__ import annotations

import json
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import select

from mindtrace.api.dependencies import get_database, get_experiment_service
from mindtrace.api.main import create_app
from mindtrace.config.settings import Settings, get_settings
from mindtrace.domain.models import DiscoveredModel
from mindtrace.experiments.service import ExperimentService
from mindtrace.inference.discovery import fingerprint
from mindtrace.inference.llama import InferenceError
from mindtrace.persistence.database import Database, ModelRecord
from mindtrace.persistence.experiment_models import (
    ApiIdempotencyRecord,
    DatasetVersion,
    ExperimentRecord,
    WorkerLeaseRecord,
)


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


def test_different_seed_submissions_share_baseline_prompt_without_collision(
    api_client: tuple[TestClient, Database, Path],
) -> None:
    client, database, _model_path = api_client
    first = client.post(
        "/api/v1/experiments",
        json={"specification": _specification()},
        headers={"Idempotency-Key": "baseline-seed-41"},
    )
    second_specification = _specification()
    second_specification["seed"] += 1
    second = client.post(
        "/api/v1/experiments",
        json={"specification": second_specification},
        headers={"Idempotency-Key": "baseline-seed-42"},
    )

    assert first.status_code == 201
    assert second.status_code == 201
    assert second.json()["experiment_id"] != first.json()["experiment_id"]
    with database.session() as session:
        assert len(list(session.scalars(select(ExperimentRecord)))) == 2


def test_concurrent_idempotent_submissions_create_one_experiment(
    api_client: tuple[TestClient, Database, Path],
) -> None:
    client, database, _model_path = api_client
    participants = 8
    barrier = Barrier(participants)
    headers = {"Idempotency-Key": "concurrent-request"}
    payload = {"specification": _specification()}

    def submit() -> tuple[int, str]:
        barrier.wait(timeout=10)
        response = client.post("/api/v1/experiments", json=payload, headers=headers)
        return response.status_code, response.json()["experiment_id"]

    with ThreadPoolExecutor(max_workers=participants) as executor:
        responses = list(executor.map(lambda _index: submit(), range(participants)))

    assert sorted(status for status, _experiment_id in responses) == [200] * 7 + [201]
    assert len({experiment_id for _status, experiment_id in responses}) == 1
    with database.session() as session:
        assert len(list(session.scalars(select(ExperimentRecord)))) == 1
        assert len(list(session.scalars(select(ApiIdempotencyRecord)))) == 1


def test_idempotent_retry_uses_original_fingerprints_after_model_changes(
    api_client: tuple[TestClient, Database, Path],
) -> None:
    client, _database, model_path = api_client
    payload = {"specification": _specification()}
    headers = {"Idempotency-Key": "same-request-after-file-change"}

    created = client.post("/api/v1/experiments", json=payload, headers=headers)
    model_path.write_bytes(b"model changed after submission")
    reused = client.post("/api/v1/experiments", json=payload, headers=headers)

    assert created.status_code == 201
    assert reused.status_code == 200
    assert reused.json()["created"] is False
    assert reused.json()["experiment_id"] == created.json()["experiment_id"]
    assert (
        reused.json()["plan"]["model_fingerprints"] == created.json()["plan"]["model_fingerprints"]
    )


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

    retried_replay = client.post(
        f"/api/v1/experiments/{experiment_id}/replay",
        headers={"Idempotency-Key": "replay-new"},
    )
    assert retried_replay.status_code == 200
    assert retried_replay.json()["experiment_id"] == unchanged_replay.json()["experiment_id"]
    assert retried_replay.json()["created"] is False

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


def test_write_origin_allows_loopback_and_rejects_dns_rebinding_hosts(
    api_client: tuple[TestClient, Database, Path],
) -> None:
    client, _database, _model_path = api_client
    dataset_line = (
        (Path(__file__).resolve().parents[2] / "datasets" / "seed" / "core-v1.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    payload = {"dataset_id": "loopback", "version": "1.0", "jsonl": dataset_line}

    local = client.post(
        "/api/v1/datasets/validate",
        json=payload,
        headers={"Origin": "http://127.0.0.1", "Host": "127.0.0.1"},
    )
    rebinding = client.post(
        "/api/v1/datasets/validate",
        json=payload,
        headers={
            "Origin": "http://attacker.example",
            "Host": "attacker.example",
        },
    )
    wrong_scheme = client.post(
        "/api/v1/datasets/validate",
        json=payload,
        headers={"Origin": "https://127.0.0.1", "Host": "127.0.0.1"},
    )

    assert local.status_code == 200
    assert rebinding.status_code == 403
    assert wrong_scheme.status_code == 403


def test_model_discovery_inspection_and_runtime_validation(
    api_client: tuple[TestClient, Database, Path],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import mindtrace.api.routes.models as model_routes

    client, _database, _model_path = api_client
    discovered_path = tmp_path / "discovered.gguf"
    discovered_path.write_bytes(b"discovered fixture")
    discovered = DiscoveredModel(
        model_id="discovered-model",
        path=discovered_path,
        filename=discovered_path.name,
        file_size=discovered_path.stat().st_size,
        architecture="test",
        quantization="Q4",
        parameter_count=None,
        context_length=1024,
        chat_template_available=False,
        compatibility="test",
        fingerprint="sha256:discovered",
        discovered_at=datetime.now(UTC),
    )
    monkeypatch.setattr(model_routes, "discover_models", lambda *_args: [discovered])
    discovery = client.post("/api/v1/models/discover")
    inspected = client.get("/api/v1/models/discovered-model")
    missing = client.get("/api/v1/models/missing-model")
    assert discovery.status_code == 200
    assert discovery.json()["total"] == 2
    assert inspected.status_code == 200
    assert inspected.json()["filename"] == "discovered.gguf"
    assert missing.status_code == 404

    calls: list[str] = []

    class FakeAdapter:
        def __init__(self, *_args: object) -> None:
            pass

        def start(self, path: Path) -> None:
            calls.append(f"start:{path.name}")

        def runtime_version(self) -> str:
            return "llama.cpp test-build"

        def stop(self) -> None:
            calls.append("stop")

    monkeypatch.setattr(model_routes, "LlamaCppAdapter", FakeAdapter)
    validated = client.post("/api/v1/models/discovered-model/validate")
    assert validated.status_code == 200
    assert validated.json()["runtime_version"] == "llama.cpp test-build"
    assert calls == ["start:discovered.gguf", "stop"]

    class BrokenAdapter(FakeAdapter):
        def start(self, _path: Path) -> None:
            raise InferenceError("model identity mismatch")

    monkeypatch.setattr(model_routes, "LlamaCppAdapter", BrokenAdapter)
    rejected = client.post("/api/v1/models/discovered-model/validate")
    assert rejected.status_code == 422
    assert rejected.json()["error"]["code"] == "model_validation_failed"
    assert calls[-1] == "stop"


def test_system_status_reports_worker_and_runtime(
    api_client: tuple[TestClient, Database, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mindtrace.api.routes.system as system_routes

    client, database, _model_path = api_client
    monkeypatch.setattr(system_routes, "_runtime", lambda _settings: (True, "llama.cpp test"))
    monkeypatch.setattr(
        system_routes,
        "_hardware",
        lambda: ("test CPU", "test GPU", "8 GiB", "test driver"),
    )
    with database.session() as session:
        lease = session.get(WorkerLeaseRecord, 1)
        assert lease is not None
        lease.owner_id = "worker-a"
        lease.expires_at = time.time() + 30
        lease.heartbeat_at = datetime.now(UTC)
        session.commit()

    status = client.get("/api/v1/system")
    ready = client.get("/health/ready")

    assert status.status_code == 200
    assert status.json()["runtime_version"] == "llama.cpp test"
    assert status.json()["worker_active"] is True
    assert status.json()["cpu"] == "test CPU"
    assert status.json()["gpu"] == "test GPU"
    assert status.json()["migration_revision"]
    assert ready.status_code == 200
    assert ready.json() == {"application": "ready", "runtime_available": True}


def test_system_runtime_and_hardware_probes_handle_available_and_missing_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mindtrace.api.routes.system as system_routes

    class FakeAdapter:
        status = "ok"

        def __init__(self, *_args: object) -> None:
            pass

        def health(self) -> dict[str, str]:
            return {"status": self.status}

        def runtime_version(self) -> str:
            return "llama.cpp test-build"

    monkeypatch.setattr(system_routes, "LlamaCppAdapter", FakeAdapter)
    settings = Settings(_env_file=None)
    assert system_routes._runtime(settings) == (True, "llama.cpp test-build")
    FakeAdapter.status = "stopped"
    assert system_routes._runtime(settings) == (False, None)

    monkeypatch.setattr(system_routes.platform, "processor", lambda: "test CPU")
    monkeypatch.setattr(
        system_routes.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0,
            stdout="Test GPU, 8 GiB, test-driver\n",
        ),
    )
    assert system_routes._hardware() == ("test CPU", "Test GPU", "8 GiB", "test-driver")
    monkeypatch.setattr(
        system_routes.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=1, stdout=""),
    )
    assert system_routes._hardware() == ("test CPU", None, None, None)
    monkeypatch.setattr(
        system_routes.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout=""),
    )
    assert system_routes._hardware() == ("test CPU", None, None, None)

    def missing_nvidia_smi(*_args: object, **_kwargs: object) -> None:
        raise FileNotFoundError("nvidia-smi is unavailable")

    monkeypatch.setattr(system_routes.subprocess, "run", missing_nvidia_smi)
    assert system_routes._hardware() == ("test CPU", None, None, None)


def test_plan_list_tasks_events_statistics_manifest_and_export_formats(
    api_client: tuple[TestClient, Database, Path],
) -> None:
    client, _database, _model_path = api_client
    payload = {"specification": _specification()}
    planned = client.post("/api/v1/experiments/plan", json=payload)
    created = client.post(
        "/api/v1/experiments",
        json=payload,
        headers={"Idempotency-Key": "inspection-request"},
    )
    experiment_id = created.json()["experiment_id"]
    cancelled = client.post(f"/api/v1/experiments/{experiment_id}/cancel")
    listed = client.get("/api/v1/experiments?offset=0&limit=10")
    inspected = client.get(f"/api/v1/experiments/{experiment_id}")
    tasks = client.get(f"/api/v1/experiments/{experiment_id}/tasks")
    events = client.get(f"/api/v1/experiments/{experiment_id}/events")
    invalid_filter = client.get(f"/api/v1/experiments/{experiment_id}/tasks?state=not-a-state")
    statistics = client.get(f"/api/v1/experiments/{experiment_id}/statistics")
    manifest = client.get(f"/api/v1/experiments/{experiment_id}/manifest")
    csv_export = client.get(f"/api/v1/experiments/{experiment_id}/export?format=csv")
    markdown_export = client.get(f"/api/v1/experiments/{experiment_id}/export?format=markdown")
    invalid_export = client.get(f"/api/v1/experiments/{experiment_id}/export?format=unsupported")

    assert planned.status_code == 200
    assert planned.json()["planned_inference_count"] == 1
    assert cancelled.status_code == 200
    assert listed.status_code == inspected.status_code == 200
    assert listed.json()["total"] == 1
    assert tasks.status_code == events.status_code == 200
    assert len(tasks.json()["items"]) == 1
    assert events.json()["total"] > 0
    assert invalid_filter.status_code == 422
    assert statistics.status_code == manifest.status_code == 200
    assert manifest.json()["experiment"]["id"] == experiment_id
    assert csv_export.status_code == markdown_export.status_code == 200
    assert b"task_id" in csv_export.content
    assert b"# Experiment report:" in markdown_export.content
    assert invalid_export.status_code == 422


def test_dataset_detail_validation_and_version_conflict(
    api_client: tuple[TestClient, Database, Path],
) -> None:
    client, _database, _model_path = api_client
    dataset_line = (
        (Path(__file__).resolve().parents[2] / "datasets" / "seed" / "core-v1.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    detail = client.get("/api/v1/datasets/core/1.0.0?offset=0&limit=1")
    missing = client.get("/api/v1/datasets/not-a-dataset/1.0.0")
    invalid = client.post(
        "/api/v1/datasets/validate",
        json={"dataset_id": "bad", "version": "1", "jsonl": "not-json"},
    )
    original = {
        "dataset_id": "conflict-dataset",
        "version": "1.0",
        "jsonl": dataset_line,
    }
    changed_case = json.loads(dataset_line)
    changed_case["baseline_prompt"] += " Add a second sentence."
    changed_jsonl = json.dumps(changed_case)
    imported = client.post("/api/v1/datasets/import", json=original)
    changed = client.post(
        "/api/v1/datasets/import",
        json={**original, "jsonl": changed_jsonl},
    )

    assert detail.status_code == 200
    assert len(detail.json()["cases"]) == 1
    assert missing.status_code == 404
    assert invalid.status_code == 422
    assert imported.status_code == 201
    assert changed.status_code == 409
    assert changed.json()["error"]["code"] == "dataset_version_conflict"


def test_result_routes_reject_missing_and_unavailable_data_and_clean_failed_exports(
    api_client: tuple[TestClient, Database, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mindtrace.api.routes.results as result_routes

    client, _database, _model_path = api_client
    missing_results = client.get("/api/v1/experiments/missing/results")
    missing_statistics = client.get("/api/v1/experiments/missing/statistics")
    missing_manifest = client.get("/api/v1/experiments/missing/manifest")
    missing_export = client.get("/api/v1/experiments/missing/export")
    created = client.post(
        "/api/v1/experiments",
        json={"specification": _specification()},
        headers={"Idempotency-Key": "failed-export"},
    )
    experiment_id = created.json()["experiment_id"]
    unavailable_manifest = client.get(f"/api/v1/experiments/{experiment_id}/manifest")

    monkeypatch.setattr(result_routes, "_MAX_EXPORT_TASKS", 0)
    oversized_export = client.get(f"/api/v1/experiments/{experiment_id}/export")
    monkeypatch.setattr(result_routes, "_MAX_EXPORT_TASKS", 10_000)

    original_mkstemp = result_routes.tempfile.mkstemp
    temporary_paths: list[Path] = []

    def tracked_mkstemp(*args: Any, **kwargs: Any) -> tuple[int, str]:
        descriptor, name = original_mkstemp(*args, **kwargs)
        temporary_paths.append(Path(name))
        return descriptor, name

    def fail_export(*_args: Any, **_kwargs: Any) -> None:
        raise ValueError("the export snapshot is unavailable")

    monkeypatch.setattr(result_routes.tempfile, "mkstemp", tracked_mkstemp)
    monkeypatch.setattr(result_routes, "export_results", fail_export)
    failed_export = client.get(f"/api/v1/experiments/{experiment_id}/export")

    assert missing_results.status_code == 404
    assert missing_statistics.status_code == missing_manifest.status_code == 404
    assert missing_export.status_code == 404
    assert unavailable_manifest.status_code == 409
    assert oversized_export.status_code == 413
    assert failed_export.status_code == 409
    assert temporary_paths and all(not path.exists() for path in temporary_paths)

    def unexpected_failure(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("unexpected export failure")

    monkeypatch.setattr(result_routes, "export_results", unexpected_failure)
    with pytest.raises(RuntimeError, match="unexpected export failure"):
        client.get(f"/api/v1/experiments/{experiment_id}/export")
    assert all(not path.exists() for path in temporary_paths)


def test_replay_rejects_unknown_and_incompatible_methodology(
    api_client: tuple[TestClient, Database, Path],
) -> None:
    client, database, _ = api_client
    response = client.post(
        "/api/v1/experiments",
        json={"specification": _specification()},
        headers={"Idempotency-Key": "methodology-original"},
    )
    experiment_id = response.json()["experiment_id"]
    assert client.post(f"/api/v1/experiments/{experiment_id}/cancel").status_code == 200
    for index, version in enumerate((None, "future")):
        with database.session() as session:
            record = session.get(ExperimentRecord, experiment_id)
            assert record is not None
            record.evaluator_version = version
            session.commit()
        replay = client.post(
            f"/api/v1/experiments/{experiment_id}/replay",
            headers={"Idempotency-Key": f"methodology-replay-{index}"},
        )
        assert replay.status_code == 409
        assert replay.json()["error"]["code"] == "replay_methodology_incompatible"


def test_resume_rejects_unknown_methodology(api_client: tuple[TestClient, Database, Path]) -> None:
    client, database, _ = api_client
    created = client.post(
        "/api/v1/experiments",
        json={"specification": _specification()},
        headers={"Idempotency-Key": "legacy-resume"},
    )
    experiment_id = created.json()["experiment_id"]
    assert client.post(f"/api/v1/experiments/{experiment_id}/pause").status_code == 200
    with database.session() as session:
        experiment = session.get(ExperimentRecord, experiment_id)
        assert experiment is not None
        experiment.evaluator_version = None
        session.commit()
    response = client.post(f"/api/v1/experiments/{experiment_id}/resume")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "methodology_incompatible"
    with database.session() as session:
        experiment = session.get(ExperimentRecord, experiment_id)
        assert experiment is not None and experiment.state == "paused"


def test_read_requests_reject_dns_rebinding_and_malformed_hosts(
    api_client: tuple[TestClient, Database, Path],
) -> None:
    client, _, _ = api_client
    for host in (
        "attacker.example",
        "localhost.attacker.example",
        "127.0.0.1:bad",
        "user@localhost",
    ):
        response = client.get("/api/v1/models", headers={"Host": host})
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "invalid_host"
    assert client.get("/health/live", headers={"Host": "localhost"}).status_code == 200
    assert client.get("/health/live", headers={"Host": "[::1]:8000"}).status_code == 200


def test_invalid_dataset_import_is_atomic(api_client: tuple[TestClient, Database, Path]) -> None:
    client, database, _ = api_client
    source = (
        (Path(__file__).resolve().parents[2] / "datasets" / "seed" / "core-v1.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    response = client.post(
        "/api/v1/datasets/import",
        json={"dataset_id": "atomic-check", "version": "1", "jsonl": source + "\n{invalid}"},
    )
    assert response.status_code == 422
    with database.session() as session:
        assert session.get(DatasetVersion, ("atomic-check", "1")) is None


def test_idempotent_retry_does_not_reconstruct_incompatible_historical_plan(
    api_client: tuple[TestClient, Database, Path],
) -> None:
    client, database, _ = api_client
    payload = {"specification": _specification()}
    headers = {"Idempotency-Key": "old-methodology"}
    created = client.post("/api/v1/experiments", json=payload, headers=headers)
    assert created.status_code == 201
    experiment_id = created.json()["experiment_id"]
    with database.session() as session:
        record = session.get(ExperimentRecord, experiment_id)
        assert record is not None
        record.mutation_engine_version = "1.1.0"
        session.commit()
    retried = client.post("/api/v1/experiments", json=payload, headers=headers)
    assert retried.status_code == 409
    assert retried.json()["error"]["code"] == "methodology_incompatible"
    with database.session() as session:
        assert len(list(session.scalars(select(ExperimentRecord)))) == 1


def test_previous_methodology_cannot_be_resumed_or_replayed(
    api_client: tuple[TestClient, Database, Path],
) -> None:
    client, database, _ = api_client
    created = client.post(
        "/api/v1/experiments",
        json={"specification": _specification()},
        headers={"Idempotency-Key": "previous-version"},
    )
    assert created.status_code == 201
    experiment_id = created.json()["experiment_id"]
    assert client.post(f"/api/v1/experiments/{experiment_id}/pause").status_code == 200
    with database.session() as session:
        experiment = session.get(ExperimentRecord, experiment_id)
        assert experiment is not None
        experiment.evaluator_version = "1.1.0"
        experiment.mutation_engine_version = "1.1.0"
        session.commit()
    resume = client.post(f"/api/v1/experiments/{experiment_id}/resume")
    assert resume.status_code == 409
    assert resume.json()["error"]["code"] == "methodology_incompatible"
    assert client.post(f"/api/v1/experiments/{experiment_id}/cancel").status_code == 200
    replay = client.post(
        f"/api/v1/experiments/{experiment_id}/replay",
        headers={"Idempotency-Key": "previous-version-replay"},
    )
    assert replay.status_code == 409
    assert replay.json()["error"]["code"] == "replay_methodology_incompatible"


def test_run_trash_preserves_identity_and_requires_terminal_state(api_client):
    client, database, _ = api_client
    headers = {"Idempotency-Key": "trash-lifecycle"}
    created = client.post(
        "/api/v1/experiments", json={"specification": _specification()}, headers=headers
    )
    assert created.status_code == 201
    identifier = created.json()["experiment_id"]
    endpoint = f"/api/v1/experiments/{identifier}"
    assert client.delete(endpoint).status_code == 409
    assert client.post(f"{endpoint}/cancel").json()["state"] == "cancelled"
    before = client.get(f"{endpoint}/results").json()
    removed = client.delete(endpoint)
    assert removed.status_code == 200
    assert removed.json()["deleted_at"] is not None
    assert client.delete(endpoint).json()["deleted_at"] == removed.json()["deleted_at"]
    assert client.get("/api/v1/experiments").json()["total"] == 0
    assert (
        client.get("/api/v1/experiments?deleted=true").json()["items"][0]["experiment_id"]
        == identifier
    )
    assert client.get(f"{endpoint}/results").json() == before
    assert (
        client.post(
            "/api/v1/experiments", json={"specification": _specification()}, headers=headers
        ).json()["experiment_id"]
        == identifier
    )
    assert client.post(f"{endpoint}/restore").json()["deleted_at"] is None
    assert client.get("/api/v1/experiments").json()["total"] == 1
    assert client.get("/api/v1/experiments?deleted=true").json()["total"] == 0


def test_model_folder_scan_and_invalid_paths(api_client, monkeypatch):
    client, _, model_path = api_client
    roots = []

    def discover(directories, cache):
        roots.extend(directories)
        return []

    monkeypatch.setattr("mindtrace.api.routes.models.discover_models", discover)
    original = client.get("/api/v1/models/directories").json()
    response = client.post(
        "/api/v1/models/discover", json={"directories": [str(model_path.parent)]}
    )
    assert response.status_code == 200
    assert roots == [model_path.parent.resolve()]
    assert client.get("/api/v1/models/directories").json() == original
    for invalid in ["relative/folder", str(model_path), str(model_path.parent / "missing")]:
        assert (
            client.post("/api/v1/models/discover", json={"directories": [invalid]}).status_code
            == 422
        )
