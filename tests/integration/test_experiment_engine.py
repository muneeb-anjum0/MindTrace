from __future__ import annotations

import os
import socket
from datetime import UTC, datetime
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import select

from mindtrace.api.dependencies import get_database, get_experiment_service
from mindtrace.api.main import create_app
from mindtrace.config.settings import Settings
from mindtrace.experiments.datasets import load_seed_dataset
from mindtrace.experiments.reporting import experiment_summary
from mindtrace.experiments.service import ExperimentService
from mindtrace.experiments.specification import ExperimentSpecification
from mindtrace.experiments.worker import ExperimentWorker
from mindtrace.inference.discovery import fingerprint, read_gguf_metadata
from mindtrace.persistence.database import (
    Database,
    ExecutionTelemetry,
    InferenceResponse,
    ModelRecord,
)
from mindtrace.persistence.experiment_models import (
    EvaluationResultRecord,
    ExecutionTaskRecord,
    ExperimentRecord,
)
from mindtrace.persistence.experiment_repositories import ExperimentRepository

pytestmark = pytest.mark.integration


def test_real_local_experiment_engine(tmp_path: Path) -> None:
    model_value = os.environ.get("MINDTRACE_TEST_MODEL")
    if not model_value:
        pytest.skip("set MINDTRACE_TEST_MODEL to run real local inference")
    model_path = Path(model_value).expanduser().resolve(strict=True)
    if not model_path.is_file():
        pytest.fail(f"MINDTRACE_TEST_MODEL is not a file: {model_path}")

    project_root = Path(__file__).resolve().parents[2]
    database_url = f"sqlite:///{tmp_path / 'experiment.db'}"
    config = Config(str(project_root / "alembic.ini"))
    config.set_main_option("script_location", str(project_root / "migrations"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    database = Database(database_url)

    model_metadata = read_gguf_metadata(model_path)
    model_fingerprint = f"sha256:{fingerprint(model_path, tmp_path / 'cache')}"
    with database.session() as session:
        session.add(
            ModelRecord(
                id="real-local-smoke",
                path=str(model_path),
                filename=model_path.name,
                file_size=model_path.stat().st_size,
                architecture=str(model_metadata.get("general.architecture", "unknown")),
                quantization=str(model_metadata.get("general.file_type", "unknown")),
                parameter_count=None,
                context_length=1024,
                chat_template_available=any(
                    key.endswith("chat_template") for key in model_metadata
                ),
                compatibility="local integration test",
                fingerprint=model_fingerprint,
                is_multimodal_projector=False,
                discovered_at=datetime.now(UTC),
            )
        )
        session.commit()

    specification = ExperimentSpecification.model_validate(
        {
            "spec_version": 1,
            "name": "Real local experiment smoke",
            "dataset_id": "core",
            "dataset_version": "1.0.0",
            "case_ids": ["fact-001"],
            "model_ids": ["real-local-smoke"],
            "seed": 20261211,
            "repetitions": 1,
            "generation_configs": [{"max_tokens": 32, "temperature": 0.0, "top_p": 1.0}],
            "evaluators": ["accepted_answer"],
            "context_size": 1024,
            "retry_policy": {
                "max_attempts": 1,
                "initial_backoff_seconds": 0.0,
                "max_backoff_seconds": 0.0,
            },
            "max_inference_count": 1,
        }
    )
    service = ExperimentService(database, fingerprint_cache_dir=tmp_path / "cache")
    prepared = service.prepare(specification)
    assert prepared.dataset.fingerprint() == load_seed_dataset().fingerprint()
    experiment_id = service.create(prepared)
    with database.session() as session:
        ExperimentRepository(session).queue(experiment_id)
        session.commit()

    settings = Settings(
        _env_file=None,
        gpu_layers=int(os.environ.get("MINDTRACE_TEST_GPU_LAYERS", "0")),
        context_size=1024,
        inference_timeout_seconds=300.0,
    )
    worker = ExperimentWorker(
        database,
        settings,
        fingerprint_cache_dir=tmp_path / "cache",
    )
    assert worker.run(experiment_id, wait=False) == 1
    summary = experiment_summary(database, experiment_id)
    assert summary["state"] == "completed"
    with database.session() as session:
        task = session.scalar(select(ExecutionTaskRecord))
        assert task is not None
        assert task.state == "succeeded"
        assert task.inference_response_id is not None
        response = session.get(InferenceResponse, task.inference_response_id)
        assert response is not None
        assert response.content.strip()
        assert session.scalar(select(EvaluationResultRecord)) is not None
        telemetry = session.scalar(select(ExecutionTelemetry))
        assert telemetry is not None
        assert telemetry.runtime_version is None or telemetry.runtime_version.strip()
        experiment = session.get(ExperimentRecord, experiment_id)
        assert experiment is not None
        assert experiment.model_snapshots == {"real-local-smoke": model_fingerprint}


def test_real_matched_two_model_comparison(tmp_path: Path) -> None:
    model_values = [
        os.environ.get("MINDTRACE_TEST_MODEL_A"),
        os.environ.get("MINDTRACE_TEST_MODEL_B"),
    ]
    if not all(model_values):
        pytest.skip("set MINDTRACE_TEST_MODEL_A and MINDTRACE_TEST_MODEL_B for model comparison")
    model_paths = [Path(value).expanduser().resolve(strict=True) for value in model_values if value]
    if model_paths[0] == model_paths[1]:
        pytest.fail("comparative testing requires two distinct model files")
    if any(not path.is_file() for path in model_paths):
        pytest.fail("both comparative model paths must identify files")

    project_root = Path(__file__).resolve().parents[2]
    database_url = f"sqlite:///{tmp_path / 'model-comparison.db'}"
    config = Config(str(project_root / "alembic.ini"))
    config.set_main_option("script_location", str(project_root / "migrations"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    database = Database(database_url)
    cache_dir = tmp_path / "cache"
    model_ids = ["comparison-a", "comparison-b"]
    fingerprints: dict[str, str] = {}
    with database.session() as session:
        for model_id, model_path in zip(model_ids, model_paths, strict=True):
            metadata = read_gguf_metadata(model_path)
            model_fingerprint = f"sha256:{fingerprint(model_path, cache_dir)}"
            fingerprints[model_id] = model_fingerprint
            session.add(
                ModelRecord(
                    id=model_id,
                    path=str(model_path),
                    filename=model_path.name,
                    file_size=model_path.stat().st_size,
                    architecture=str(metadata.get("general.architecture", "unknown")),
                    quantization=str(metadata.get("general.file_type", "unknown")),
                    parameter_count=None,
                    context_length=1024,
                    chat_template_available=any(key.endswith("chat_template") for key in metadata),
                    compatibility="local comparative integration test",
                    fingerprint=model_fingerprint,
                    is_multimodal_projector=False,
                    discovered_at=datetime.now(UTC),
                )
            )
        session.commit()

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server_port = sock.getsockname()[1]
    binary_value = os.environ.get("MINDTRACE_LLAMA_SERVER_BINARY")
    settings = Settings(
        _env_file=None,
        database_url=database_url,
        llama_server_url=f"http://127.0.0.1:{server_port}",
        llama_server_binary=Path(binary_value).expanduser() if binary_value else None,
        llama_server_port=server_port,
        gpu_layers=int(os.environ.get("MINDTRACE_TEST_GPU_LAYERS", "0")),
        context_size=1024,
        inference_timeout_seconds=300.0,
    )
    application = create_app()
    application.dependency_overrides[get_database] = lambda: database
    application.dependency_overrides[get_experiment_service] = lambda: ExperimentService(
        database,
        fingerprint_cache_dir=cache_dir,
    )
    specification: dict[str, object] = {
        "spec_version": 1,
        "name": "Matched local model comparison",
        "dataset_id": "core",
        "dataset_version": "1.0.0",
        "case_ids": ["fact-001", "arith-001", "logic-001", "evidence-001"],
        "model_ids": model_ids,
        "seed": 20261211,
        "repetitions": 1,
        "generation_configs": [{"max_tokens": 32, "temperature": 0.0, "top_p": 1.0}],
        "context_size": 1024,
        "request_timeout_seconds": 300.0,
        "retry_policy": {
            "max_attempts": 1,
            "initial_backoff_seconds": 0.0,
            "max_backoff_seconds": 0.0,
        },
        "max_inference_count": 8,
    }

    with TestClient(application, base_url="http://127.0.0.1") as client:
        submission = client.post(
            "/api/v1/experiments",
            headers={"Idempotency-Key": "real-paired-comparison"},
            json={"specification": specification},
        )
        assert submission.status_code == 201, submission.text
        experiment_id = submission.json()["experiment_id"]
        worker = ExperimentWorker(
            database,
            settings,
            fingerprint_cache_dir=cache_dir,
        )
        assert worker.run(experiment_id, wait=False) == 8

        experiment_status = client.get(f"/api/v1/experiments/{experiment_id}")
        results = client.get(f"/api/v1/experiments/{experiment_id}/results?limit=100")
        comparison = client.get(f"/api/v1/experiments/{experiment_id}/statistics")
        manifest = client.get(f"/api/v1/experiments/{experiment_id}/manifest")
        exported = client.get(f"/api/v1/experiments/{experiment_id}/export?format=json")
        replay = client.post(
            f"/api/v1/experiments/{experiment_id}/replay",
            headers={"Idempotency-Key": "real-paired-replay"},
        )

        assert experiment_status.json()["state"] == "completed"
        assert len(results.json()["items"]) == 8
        assert comparison.json()["model_comparisons"]
        assert manifest.json()["experiment"]["id"] == experiment_id
        assert len(exported.json()["results"]) == 8
        assert replay.status_code == 201
        assert replay.json()["experiment_id"] != experiment_id
        assert replay.json()["state"] == "queued"

    with database.session() as session:
        tasks = list(
            session.scalars(
                select(ExecutionTaskRecord).where(
                    ExecutionTaskRecord.experiment_id == experiment_id
                )
            )
        )
        assert len(tasks) == 8
        seeds_by_case: dict[str, set[int]] = {}
        for task in tasks:
            seeds_by_case.setdefault(task.case_id, set()).add(task.seed)
            assert task.inference_response_id is not None
        assert all(len(seeds) == 1 for seeds in seeds_by_case.values())
        experiment = session.get(ExperimentRecord, experiment_id)
        assert experiment is not None
        assert experiment.model_snapshots == fingerprints

    application.dependency_overrides.clear()
    database.engine.dispose()
