from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import func, select

from mindtrace.config.settings import Settings
from mindtrace.experiments.datasets import DatasetSnapshot, load_jsonl
from mindtrace.experiments.evaluation import EvaluationResult, EvaluatorRegistry
from mindtrace.experiments.planner import plan_experiment
from mindtrace.experiments.reporting import create_manifest, export_results
from mindtrace.experiments.specification import ExperimentSpecification
from mindtrace.experiments.worker import ExperimentWorker, InferenceProvider
from mindtrace.inference.discovery import fingerprint
from mindtrace.inference.llama import InferenceError, InferenceResult
from mindtrace.persistence.database import (
    Database,
    ExecutionTelemetry,
    InferenceRequest,
    InferenceResponse,
    ModelRecord,
    RuntimeConfiguration,
)
from mindtrace.persistence.experiment_models import (
    EvaluationResultRecord,
    ExecutionAttemptRecord,
    ExecutionTaskRecord,
    ExperimentManifestRecord,
    ExperimentRecord,
)
from mindtrace.persistence.experiment_repositories import ExperimentRepository

ROOT = Path(__file__).resolve().parents[2]
SEED_DATASET = ROOT / "datasets" / "seed" / "core-v1.jsonl"


class FakeProvider:
    def __init__(
        self,
        response: str,
        *,
        fail_count: int = 0,
    ) -> None:
        self.response = response
        self.fail_count = fail_count
        self.inference_calls = 0
        self.started_paths: list[Path] = []
        self.stopped = False

    def start(self, model_path: Path) -> None:
        self.started_paths.append(model_path)

    def infer(
        self,
        prompt: str,
        *,
        chat_template_available: bool,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        request_id: str,
    ) -> InferenceResult:
        self.inference_calls += 1
        if self.inference_calls <= self.fail_count:
            raise InferenceError("temporary fake runtime failure")
        return InferenceResult(
            request_id=request_id,
            content=self.response,
            prompt_tokens=8,
            completion_tokens=1,
            duration_seconds=0.1,
            first_token_seconds=None,
            throughput=10.0,
            raw={"content": self.response},
        )

    def runtime_version(self) -> str:
        return "fake-runtime 1.0"

    def stop(self) -> None:
        self.stopped = True


class FlakyEvaluator:
    def __init__(self) -> None:
        self.calls = 0
        self.registry = EvaluatorRegistry()

    def evaluate(self, case, response: str) -> EvaluationResult:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("temporary evaluation failure")
        return self.registry.evaluate(case, response)


def _database(tmp_path: Path) -> Database:
    database_url = f"sqlite:///{tmp_path / 'worker.db'}"
    project_root = Path(__file__).resolve().parents[2]
    config = Config(str(project_root / "alembic.ini"))
    config.set_main_option("script_location", str(project_root / "migrations"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    return Database(database_url)


def _create_experiment(
    database: Database,
    model_path: Path,
    cache_dir: Path,
    *,
    max_attempts: int = 1,
    queue_experiment: bool = True,
    request_timeout_seconds: float = 120.0,
) -> str:
    dataset: DatasetSnapshot = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    spec = ExperimentSpecification.model_validate(
        {
            "spec_version": 1,
            "name": "Worker integration test",
            "dataset_id": "core",
            "dataset_version": "1.0.0",
            "case_ids": ["fact-001"],
            "model_ids": ["model-a"],
            "seed": 3,
            "repetitions": 1,
            "request_timeout_seconds": request_timeout_seconds,
            "retry_policy": {
                "max_attempts": max_attempts,
                "initial_backoff_seconds": 0.0,
                "max_backoff_seconds": 0.0,
            },
        }
    )
    model_hash = fingerprint(model_path, cache_dir)
    with database.session() as session:
        session.add(
            ModelRecord(
                id="model-a",
                path=str(model_path),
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
        plan = plan_experiment(spec, dataset, {"model-a": f"sha256:{model_hash}"})
        repository = ExperimentRepository(session)
        experiment_id = repository.create(spec, dataset, plan)
        if queue_experiment:
            repository.queue(experiment_id)
        session.commit()
    return experiment_id


def _assert_experiment_state(database: Database, experiment_id: str, expected: str) -> None:
    with database.session() as session:
        experiment = session.get(ExperimentRecord, experiment_id)
        assert experiment is not None
        assert experiment.state == expected


def test_worker_persists_inference_evaluation_and_measured_telemetry(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    model_path = tmp_path / "fake-model.gguf"
    model_path.write_bytes(b"portable fake model fixture")
    cache_dir = tmp_path / "fingerprints"
    experiment_id = _create_experiment(
        database,
        model_path,
        cache_dir,
        request_timeout_seconds=37.0,
    )
    provider = FakeProvider("Mars")
    created_providers: list[FakeProvider] = []
    provider_timeouts: list[float] = []

    def factory(_path: Path, _context_size: int, timeout: float) -> InferenceProvider:
        created_providers.append(provider)
        provider_timeouts.append(timeout)
        return provider

    worker = ExperimentWorker(
        database,
        Settings(_env_file=None, gpu_layers=0),
        provider_factory=factory,
        worker_id="worker-test",
        fingerprint_cache_dir=cache_dir,
    )

    assert worker.run(experiment_id) == 1
    _assert_experiment_state(database, experiment_id, "completed")
    assert provider.inference_calls == 1
    assert provider.started_paths == [model_path.resolve()]
    assert provider.stopped
    assert len(created_providers) == 1
    assert provider_timeouts == [37.0]
    with database.session() as session:
        task = session.scalar(select(ExecutionTaskRecord))
        assert task is not None
        assert task.state == "succeeded"
        assert task.inference_response_id is not None
        result = session.scalar(select(EvaluationResultRecord))
        assert result is not None
        assert result.outcome == "correct"
        response = session.get(InferenceResponse, task.inference_response_id)
        assert response is not None
        assert response.duration_seconds == 0.1
        assert session.scalar(select(func.count()).select_from(InferenceRequest)) == 1
        telemetry = session.scalar(select(ExecutionTelemetry))
        assert telemetry is not None
        assert telemetry.runtime_version == "fake-runtime 1.0"
        assert telemetry.available_memory_bytes is None
        runtime_configuration = session.scalar(select(RuntimeConfiguration))
        assert runtime_configuration is not None
        assert runtime_configuration.request_id == telemetry.request_id
        assert runtime_configuration.context_size == 2048


def test_worker_rejects_experiment_that_has_not_been_queued(tmp_path: Path) -> None:
    database = _database(tmp_path)
    model_path = tmp_path / "fake-model.gguf"
    model_path.write_bytes(b"not yet queued model")
    experiment_id = _create_experiment(
        database,
        model_path,
        tmp_path / "fingerprints",
        queue_experiment=False,
    )
    worker = ExperimentWorker(
        database,
        Settings(_env_file=None, gpu_layers=0),
        worker_id="worker-unvalidated",
    )

    with pytest.raises(RuntimeError, match="is not runnable from state validated"):
        worker.run(experiment_id)


def test_worker_retries_inference_errors_and_records_each_attempt(tmp_path: Path) -> None:
    database = _database(tmp_path)
    model_path = tmp_path / "fake-model.gguf"
    model_path.write_bytes(b"retry model")
    cache_dir = tmp_path / "fingerprints"
    experiment_id = _create_experiment(database, model_path, cache_dir, max_attempts=2)
    provider = FakeProvider("Mars", fail_count=1)
    worker = ExperimentWorker(
        database,
        Settings(_env_file=None, gpu_layers=0),
        provider_factory=lambda _path, _context, _timeout: provider,
        worker_id="worker-retry",
        fingerprint_cache_dir=cache_dir,
    )

    assert worker.run(experiment_id) == 2
    _assert_experiment_state(database, experiment_id, "completed")
    assert provider.inference_calls == 2
    with database.session() as session:
        attempts = list(
            session.scalars(
                select(ExecutionAttemptRecord).order_by(ExecutionAttemptRecord.attempt_number)
            )
        )
        assert [attempt.state for attempt in attempts] == ["retryable_failure", "succeeded"]
        telemetry = list(session.scalars(select(ExecutionTelemetry)))
        assert sorted(item.error_class is None for item in telemetry) == [False, True]


def test_evaluation_retry_reuses_persisted_inference_response(tmp_path: Path) -> None:
    database = _database(tmp_path)
    model_path = tmp_path / "fake-model.gguf"
    model_path.write_bytes(b"evaluation retry model")
    cache_dir = tmp_path / "fingerprints"
    experiment_id = _create_experiment(database, model_path, cache_dir, max_attempts=2)
    provider = FakeProvider("Mars")
    evaluator = FlakyEvaluator()
    worker = ExperimentWorker(
        database,
        Settings(_env_file=None, gpu_layers=0),
        provider_factory=lambda _path, _context, _timeout: provider,
        evaluator=evaluator,
        worker_id="worker-evaluation-retry",
        fingerprint_cache_dir=cache_dir,
    )

    with pytest.raises(RuntimeError, match="temporary evaluation failure"):
        worker.run(experiment_id)
    assert provider.inference_calls == 1
    assert worker.run(experiment_id) == 1
    _assert_experiment_state(database, experiment_id, "completed")
    assert provider.inference_calls == 1
    assert evaluator.calls == 2
    with database.session() as session:
        assert session.scalar(select(func.count()).select_from(InferenceResponse)) == 1
        attempts = list(session.scalars(select(ExecutionAttemptRecord)))
        assert len(attempts) == 2
        assert attempts[0].state == "retryable_failure"
        result = session.scalar(select(EvaluationResultRecord))
        assert result is not None
        assert result.outcome == "correct"


def test_failed_runtime_startup_is_persisted_without_fake_success(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    model_path = tmp_path / "fake-model.gguf"
    model_path.write_bytes(b"startup failure model")
    cache_dir = tmp_path / "fingerprints"
    experiment_id = _create_experiment(database, model_path, cache_dir)

    class StartupFailureProvider(FakeProvider):
        def start(self, model_path: Path) -> None:
            super().start(model_path)
            raise InferenceError("server failed to load requested model")

    provider = StartupFailureProvider("Mars")
    worker = ExperimentWorker(
        database,
        Settings(_env_file=None, gpu_layers=0),
        provider_factory=lambda _path, _context, _timeout: provider,
        worker_id="worker-start-failure",
        fingerprint_cache_dir=cache_dir,
    )

    assert worker.run(experiment_id) == 1
    _assert_experiment_state(database, experiment_id, "completed_with_errors")
    assert provider.inference_calls == 0
    assert provider.stopped
    with database.session() as session:
        task = session.scalar(select(ExecutionTaskRecord))
        assert task is not None
        assert task.state == "permanent_failure"
        assert task.error_class == "InferenceError"
        assert task.inference_response_id is None
        assert session.scalar(select(func.count()).select_from(InferenceResponse)) == 0
        telemetry = session.scalar(select(ExecutionTelemetry))
        assert telemetry is not None
        assert telemetry.error_class == "InferenceError"
        runtime_configuration = session.scalar(select(RuntimeConfiguration))
        assert runtime_configuration is not None
        assert runtime_configuration.request_id == telemetry.request_id
        assert runtime_configuration.runtime_version is None


def test_manifest_is_immutable_and_exports_are_atomic_and_csv_safe(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    model_path = tmp_path / "fake-model.gguf"
    model_path.write_bytes(b"manifest test model")
    cache_dir = tmp_path / "fingerprints"
    experiment_id = _create_experiment(database, model_path, cache_dir)
    malicious_csv = '=HYPERLINK("https://example.invalid","open")'
    provider = FakeProvider(malicious_csv)
    worker = ExperimentWorker(
        database,
        Settings(
            _env_file=None,
            gpu_layers=0,
            llama_server_url="http://127.0.0.1:8080",
        ),
        provider_factory=lambda _path, _context, _timeout: provider,
        worker_id="worker-export",
        fingerprint_cache_dir=cache_dir,
    )
    worker.run(experiment_id)
    with database.session() as session:
        session.add(
            RuntimeConfiguration(
                request_id=None,
                server_url="http://127.0.0.1:9999",
                binary_path=None,
                runtime_version="unrelated-runtime",
                gpu_layers=0,
                context_size=1024,
                created_at=datetime.now(UTC),
            )
        )
        session.commit()

    manifest = create_manifest(database, experiment_id)
    assert manifest["manifest_schema_version"] == 2
    assert manifest["dataset"]["case_count"] == 48
    assert manifest["execution"]["evaluation_outcomes"] == {"incorrect": 1}
    assert manifest["execution"]["runtime_versions"] == ["fake-runtime 1.0"]
    assert manifest["execution"]["runtime_configurations"][0]["context_size"] == 2048
    assert manifest["execution"]["runtime_configurations"][0]["endpoint"] == (
        "http://127.0.0.1:8080"
    )
    assert len(manifest["execution"]["runtime_configurations"]) == 1
    assert manifest["evaluator_version"] == "1.0.0"
    assert manifest["mutation_engine_version"] == "1.0.0"
    task_schedule = manifest["execution"]["task_schedule"]
    assert len(task_schedule) == 1
    assert task_schedule[0]["ordinal"] == 0
    assert task_schedule[0]["prompt"] == "Which planet is commonly called the Red Planet?"
    assert (
        manifest["execution"]["runtime_configurations"][0]["task_id"] == task_schedule[0]["task_id"]
    )
    assert create_manifest(database, experiment_id) == manifest
    with database.session() as session:
        stored = session.scalar(select(ExperimentManifestRecord))
        assert stored is not None
        assert stored.manifest == manifest

    json_path = tmp_path / "exports" / "result.json"
    csv_path = tmp_path / "exports" / "result.csv"
    export_results(database, experiment_id, json_path, format="json")
    exported = json.loads(json_path.read_text(encoding="utf-8"))
    assert exported["manifest"] == manifest
    assert len(exported["results"]) == 1
    with pytest.raises(FileExistsError):
        export_results(database, experiment_id, json_path, format="json")

    export_results(database, experiment_id, csv_path, format="csv")
    with csv_path.open(encoding="utf-8", newline="") as file:
        row = next(csv.DictReader(file))
    assert row["response"] == "'" + malicious_csv
