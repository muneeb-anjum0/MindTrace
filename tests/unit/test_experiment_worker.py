from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import func, select, update

from mindtrace.config.settings import Settings
from mindtrace.experiments.datasets import DatasetSnapshot, load_jsonl
from mindtrace.experiments.evaluation import EVALUATOR_VERSION, EvaluationResult, EvaluatorRegistry
from mindtrace.experiments.planner import plan_experiment
from mindtrace.experiments.reporting import analysis_report, create_manifest, export_results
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
    WorkerLeaseRecord,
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
    repetitions: int = 1,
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
            "repetitions": repetitions,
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
        assert telemetry.cpu_fallback is None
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
        assert attempts[0].error_class == "InferenceError"
        task = session.scalar(select(ExecutionTaskRecord))
        assert task is not None and task.error_class is None and task.error_message is None
        telemetry = list(session.scalars(select(ExecutionTelemetry)))
        assert sorted(item.error_class is None for item in telemetry) == [False, True]
    report = analysis_report(database, experiment_id)
    assert sum(group.errors for group in report.groups.values()) == 0
    assert sum(group.correct for group in report.groups.values()) == 1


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


def test_worker_interruption_recovers_after_lease_expiry(tmp_path: Path) -> None:
    database = _database(tmp_path)
    model_path = tmp_path / "interrupted-model.gguf"
    model_path.write_bytes(b"interrupted model fixture")
    cache_dir = tmp_path / "fingerprints"
    experiment_id = _create_experiment(
        database,
        model_path,
        cache_dir,
        max_attempts=2,
    )

    class InterruptingProvider(FakeProvider):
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
            raise KeyboardInterrupt

    interrupted_provider = InterruptingProvider("unused")
    interrupted_worker = ExperimentWorker(
        database,
        Settings(_env_file=None, gpu_layers=0),
        provider_factory=lambda _path, _context, _timeout: interrupted_provider,
        worker_id="worker-interrupted",
        fingerprint_cache_dir=cache_dir,
    )

    with pytest.raises(KeyboardInterrupt):
        interrupted_worker.run(experiment_id, wait=False)
    assert interrupted_provider.stopped
    with database.session() as session:
        task = session.scalar(select(ExecutionTaskRecord))
        assert task is not None
        assert task.state == "running"
        assert task.attempt_count == 1
        assert task.inference_response_id is None
        session.execute(
            update(WorkerLeaseRecord).where(WorkerLeaseRecord.id == 1).values(expires_at=0)
        )
        session.execute(
            update(ExecutionTaskRecord)
            .where(ExecutionTaskRecord.id == task.id)
            .values(lease_expires_at=0)
        )
        session.commit()

    recovery_provider = FakeProvider("Mars")
    recovery_worker = ExperimentWorker(
        database,
        Settings(_env_file=None, gpu_layers=0),
        provider_factory=lambda _path, _context, _timeout: recovery_provider,
        worker_id="worker-recovery",
        fingerprint_cache_dir=cache_dir,
    )
    assert recovery_worker.run(experiment_id, wait=False) == 1
    _assert_experiment_state(database, experiment_id, "completed")
    assert recovery_provider.inference_calls == 1
    with database.session() as session:
        attempts = list(
            session.scalars(
                select(ExecutionAttemptRecord).order_by(ExecutionAttemptRecord.attempt_number)
            )
        )
        assert [attempt.state for attempt in attempts] == ["retryable_failure", "succeeded"]
        assert session.scalar(select(func.count()).select_from(InferenceResponse)) == 1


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
    assert manifest["manifest_schema_version"] == 4
    assert manifest["dataset"]["case_count"] == 48
    assert manifest["execution"]["evaluation_outcomes"] == {"incorrect": 1}
    assert manifest["execution"]["runtime_versions"] == ["fake-runtime 1.0"]
    assert manifest["execution"]["runtime_configurations"][0]["context_size"] == 2048
    assert manifest["execution"]["runtime_configurations"][0]["endpoint"] == (
        "http://127.0.0.1:8080"
    )
    assert len(manifest["execution"]["runtime_configurations"]) == 1
    assert manifest["evaluator_version"] == EVALUATOR_VERSION
    assert manifest["mutation_engine_version"] == "1.2.0"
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


def test_methodology_provenance_survives_upgrade_and_rejects_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mindtrace.persistence import experiment_repositories

    database = _database(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"provenance")
    experiment_id = _create_experiment(database, model, tmp_path / "cache")
    with database.session() as session:
        record = session.get(ExperimentRecord, experiment_id)
        assert record is not None
        assert record.evaluator_version == EVALUATOR_VERSION
        assert record.mutation_engine_version == "1.2.0"
    monkeypatch.setattr(experiment_repositories, "EVALUATOR_VERSION", "future-version")
    worker = ExperimentWorker(database, Settings(_env_file=None, gpu_layers=0))
    with pytest.raises(ValueError, match="methodology is unknown or incompatible"):
        worker.run(experiment_id, wait=False)
    with database.session() as session:
        task = session.scalar(select(ExecutionTaskRecord))
        assert task is not None and task.attempt_count == 0
    monkeypatch.undo()
    provider = FakeProvider("Paris")
    worker = ExperimentWorker(
        database,
        Settings(_env_file=None, gpu_layers=0),
        provider_factory=lambda *_: provider,
        fingerprint_cache_dir=tmp_path / "cache",
    )
    assert worker.run(experiment_id) == 1
    monkeypatch.setattr(experiment_repositories, "EVALUATOR_VERSION", "future-version")
    manifest = create_manifest(database, experiment_id)
    assert manifest["evaluator_version"] == EVALUATOR_VERSION
    assert manifest["evaluation_provenance"]["versions"] == [EVALUATOR_VERSION]


def test_legacy_unknown_methodology_cannot_resume_and_is_not_relabelled(tmp_path: Path) -> None:
    database = _database(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"legacy")
    experiment_id = _create_experiment(database, model, tmp_path / "cache")
    with database.session() as session:
        record = session.get(ExperimentRecord, experiment_id)
        assert record is not None
        record.evaluator_version = None
        record.mutation_engine_version = None
        session.commit()
    with pytest.raises(ValueError, match="methodology is unknown or incompatible"):
        ExperimentWorker(database, Settings(_env_file=None)).run(experiment_id, wait=False)
    with database.session() as session:
        record = session.get(ExperimentRecord, experiment_id)
        assert record is not None
        record.state = "cancelled"
        session.commit()
    manifest = create_manifest(database, experiment_id)
    assert manifest["evaluator_version"] is None
    assert manifest["mutation_engine_version"] is None


def test_evaluation_version_mismatch_is_reported(tmp_path: Path) -> None:
    database = _database(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"mixed versions")
    experiment_id = _create_experiment(database, model, tmp_path / "cache")
    worker = ExperimentWorker(
        database,
        Settings(_env_file=None, gpu_layers=0),
        provider_factory=lambda *_: FakeProvider("Paris"),
        fingerprint_cache_dir=tmp_path / "cache",
    )
    assert worker.run(experiment_id) == 1
    with database.session() as session:
        result = session.scalar(select(EvaluationResultRecord))
        assert result is not None
        result.evaluator_version = "different-version"
        session.commit()
    manifest = create_manifest(database, experiment_id)
    assert manifest["evaluator_version"] == "different-version"
    assert manifest["evaluation_provenance"]["planned_version"] == EVALUATOR_VERSION
    assert manifest["evaluation_provenance"]["matches_plan"] is False


def test_provenance_migration_preserves_legacy_experiment_without_guessing(tmp_path: Path) -> None:
    database = _database(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"migration")
    experiment_id = _create_experiment(database, model, tmp_path / "cache")
    database.engine.dispose()
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.attributes["database_url"] = f"sqlite:///{tmp_path / 'worker.db'}"
    command.downgrade(config, "4a61d229b2f3")
    command.upgrade(config, "head")
    migrated = Database(f"sqlite:///{tmp_path / 'worker.db'}")
    with migrated.session() as session:
        experiment = session.get(ExperimentRecord, experiment_id)
        assert experiment is not None
        assert experiment.state == "queued"
        assert experiment.evaluator_version is None
        assert experiment.mutation_engine_version is None
        assert session.scalar(select(ExecutionTaskRecord)) is not None


def test_mixed_results_are_explicit_and_block_further_execution(tmp_path: Path) -> None:
    database = _database(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"mixed methodology")
    experiment_id = _create_experiment(
        database, model, tmp_path / "cache", repetitions=3, max_attempts=2
    )
    worker = ExperimentWorker(
        database,
        Settings(_env_file=None, gpu_layers=0),
        provider_factory=lambda *_: FakeProvider("Paris"),
        fingerprint_cache_dir=tmp_path / "cache",
    )
    assert worker.run(experiment_id, max_tasks=2) == 2
    with database.session() as session:
        results = list(
            session.scalars(select(EvaluationResultRecord).order_by(EvaluationResultRecord.id))
        )
        assert len(results) == 2
        results[0].evaluator_version = "older-version"
        session.commit()
    with pytest.raises(ValueError, match="unknown or mixed evaluation methodology"):
        worker.run(experiment_id, wait=False)
    with database.session() as session:
        repository = ExperimentRepository(session)
        repository.cancel(experiment_id)
        session.commit()
    manifest = create_manifest(database, experiment_id)
    assert manifest["evaluator_version"] is None
    assert manifest["evaluation_provenance"]["mixed"] is True
    assert set(manifest["evaluation_provenance"]["versions"]) == {
        EVALUATOR_VERSION,
        "older-version",
    }


def test_legacy_manifest_labels_are_masked_without_rewriting_storage(tmp_path: Path) -> None:
    database = _database(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"legacy manifest")
    experiment_id = _create_experiment(database, model, tmp_path / "cache")
    old_manifest = {
        "manifest_schema_version": 2,
        "evaluator_version": "unverified-old-label",
        "mutation_engine_version": "unverified-old-label",
    }
    with database.session() as session:
        record = session.get(ExperimentRecord, experiment_id)
        assert record is not None
        record.evaluator_version = None
        record.mutation_engine_version = None
        record.state = "cancelled"
        session.add(
            ExperimentManifestRecord(
                experiment_id=experiment_id,
                schema_version=2,
                fingerprint="old-fingerprint",
                manifest=old_manifest,
                created_at=datetime.now(UTC),
            )
        )
        session.commit()
    exposed = create_manifest(database, experiment_id)
    assert exposed["evaluator_version"] is None
    assert exposed["mutation_engine_version"] is None
    assert "unverified" in exposed["legacy_methodology_notice"]
    with database.session() as session:
        stored = session.scalar(select(ExperimentManifestRecord))
        assert stored is not None
        assert stored.manifest == old_manifest
        assert stored.fingerprint == "old-fingerprint"


def test_telemetry_migration_preserves_existing_values_and_allows_unknown(tmp_path: Path) -> None:
    database = _database(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"telemetry migration")
    experiment_id = _create_experiment(database, model, tmp_path / "cache")
    worker = ExperimentWorker(
        database,
        Settings(_env_file=None, gpu_layers=0),
        provider_factory=lambda *_: FakeProvider("Mars"),
        fingerprint_cache_dir=tmp_path / "cache",
    )
    assert worker.run(experiment_id) == 1
    with database.session() as session:
        telemetry = session.scalar(select(ExecutionTelemetry))
        assert telemetry is not None and telemetry.cpu_fallback is None
        telemetry.cpu_fallback = True
        session.commit()
    database.engine.dispose()
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.attributes["database_url"] = f"sqlite:///{tmp_path / 'worker.db'}"
    command.downgrade(config, "b317c19642a0")
    command.upgrade(config, "head")
    migrated = Database(f"sqlite:///{tmp_path / 'worker.db'}")
    with migrated.session() as session:
        telemetry = session.scalar(select(ExecutionTelemetry))
        assert telemetry is not None and telemetry.cpu_fallback is True
        telemetry.cpu_fallback = None
        session.commit()


def test_worker_instances_have_distinct_fencing_ids_even_with_same_label(tmp_path: Path) -> None:
    database = _database(tmp_path)
    settings = Settings(_env_file=None)
    first = ExperimentWorker(database, settings, worker_id="shared-label")
    second = ExperimentWorker(database, settings, worker_id="shared-label")
    assert first.worker_id != second.worker_id
    assert first.worker_id.startswith("shared-label-")
    assert second.worker_id.startswith("shared-label-")
    assert first._run_lock.acquire(blocking=False)
    try:
        with pytest.raises(RuntimeError, match="cannot run concurrently"):
            first.run("unused")
    finally:
        first._run_lock.release()


def test_restarted_worker_with_same_label_fences_expired_attempt(tmp_path: Path) -> None:
    from mindtrace.persistence.task_queue import TaskQueue, WorkerLeaseLostError

    database = _database(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"worker fencing")
    experiment_id = _create_experiment(database, model, tmp_path / "cache", max_attempts=2)
    settings = Settings(_env_file=None)
    first = ExperimentWorker(database, settings, worker_id="same-label")
    second = ExperimentWorker(database, settings, worker_id="same-label")
    with database.session() as session:
        task_id = TaskQueue(session).claim_next(first.worker_id, experiment_id=experiment_id)
    assert task_id is not None
    with database.session() as session:
        task = session.get(ExecutionTaskRecord, task_id)
        lease = session.get(WorkerLeaseRecord, 1)
        assert task is not None and lease is not None
        task.lease_expires_at = 0
        lease.expires_at = 0
        session.commit()
    with database.session() as session:
        assert (
            TaskQueue(session).claim_next(second.worker_id, experiment_id=experiment_id) == task_id
        )
    with database.session() as session:
        with pytest.raises(WorkerLeaseLostError):
            TaskQueue(session).mark_running(first.worker_id, task_id)
    with database.session() as session:
        TaskQueue(session).mark_running(second.worker_id, task_id)


def test_attempt_owner_migration_recovers_only_current_owner(tmp_path: Path) -> None:
    from mindtrace.persistence.task_queue import TaskQueue

    database = _database(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"attempt owner migration")
    experiment_id = _create_experiment(database, model, tmp_path / "cache")
    with database.session() as session:
        task_id = TaskQueue(session).claim_next("legacy-active-owner", experiment_id=experiment_id)
    assert task_id is not None
    database.engine.dispose()
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.attributes["database_url"] = f"sqlite:///{tmp_path / 'worker.db'}"
    command.downgrade(config, "e821c6f98472")
    command.upgrade(config, "head")
    migrated = Database(f"sqlite:///{tmp_path / 'worker.db'}")
    with migrated.session() as session:
        attempt = session.scalar(select(ExecutionAttemptRecord))
        assert attempt is not None
        assert attempt.owner_id == "legacy-active-owner"


def test_cancellation_during_inference_preserves_completed_result(tmp_path: Path) -> None:
    database = _database(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"cancel interleaving")
    experiment_id = _create_experiment(database, model, tmp_path / "cache")

    class CancelDuringInference(FakeProvider):
        def infer(self, *args, **kwargs):
            with database.session() as session:
                ExperimentRepository(session).cancel(experiment_id)
                session.commit()
            return super().infer(*args, **kwargs)

    worker = ExperimentWorker(
        database,
        Settings(_env_file=None, gpu_layers=0),
        provider_factory=lambda *_: CancelDuringInference("Mars"),
        fingerprint_cache_dir=tmp_path / "cache",
    )
    assert worker.run(experiment_id, wait=False) == 1
    with database.session() as session:
        experiment = session.get(ExperimentRecord, experiment_id)
        task = session.scalar(select(ExecutionTaskRecord))
        result = session.scalar(select(EvaluationResultRecord))
        assert experiment is not None and experiment.state == "cancelled"
        assert task is not None and task.state == "succeeded"
        assert result is not None and result.outcome == "correct"


def test_worker_checks_planned_model_fingerprint_not_updated_registry(tmp_path: Path) -> None:
    database = _database(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"planned model")
    cache = tmp_path / "cache"
    experiment_id = _create_experiment(database, model, cache)
    model.write_bytes(b"different model content")
    changed_fingerprint = f"sha256:{fingerprint(model, cache)}"
    with database.session() as session:
        record = session.get(ModelRecord, "model-a")
        assert record is not None
        record.fingerprint = changed_fingerprint
        session.commit()
    provider = FakeProvider("Mars")
    worker = ExperimentWorker(
        database,
        Settings(_env_file=None, gpu_layers=0),
        provider_factory=lambda *_: provider,
        fingerprint_cache_dir=cache,
    )
    with pytest.raises(RuntimeError, match="changed after experiment planning"):
        worker.run(experiment_id)
    assert provider.inference_calls == 0
    assert not provider.started_paths


def test_worker_rejects_changed_persisted_dataset_before_inference(tmp_path: Path) -> None:
    from mindtrace.persistence.experiment_models import DatasetVersion

    database = _database(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"dataset integrity")
    cache = tmp_path / "cache"
    experiment_id = _create_experiment(database, model, cache)
    with database.session() as session:
        record = session.get(DatasetVersion, ("core", "1.0.0"))
        assert record is not None
        changed = dict(record.content)
        cases = [dict(item) for item in changed["cases"]]
        cases[0]["baseline_prompt"] = "Changed after planning"
        changed["cases"] = cases
        record.content = changed
        session.commit()
    provider = FakeProvider("Mars")
    worker = ExperimentWorker(
        database,
        Settings(_env_file=None),
        provider_factory=lambda *_: provider,
        fingerprint_cache_dir=cache,
    )
    with pytest.raises(RuntimeError, match="dataset does not match the planned fingerprint"):
        worker.run(experiment_id)
    assert provider.inference_calls == 0
    assert not provider.started_paths


def test_adaptive_worker_runs_five_requests_and_keeps_runtime_lease(tmp_path: Path) -> None:
    import threading

    from mindtrace.experiments.scheduling import CapacityDecision
    from mindtrace.persistence.experiment_models import WorkerLeaseRecord
    from mindtrace.persistence.task_queue import TaskQueue

    database = _database(tmp_path)
    model = tmp_path / "parallel.gguf"
    model.write_bytes(b"parallel test fixture")
    experiment_id = _create_experiment(database, model, tmp_path / "cache", repetitions=10)
    barrier = threading.Barrier(5, timeout=10)
    lock = threading.Lock()

    class ParallelProvider(FakeProvider):
        active = 0
        maximum = 0

        def infer(self, prompt: str, **kwargs) -> InferenceResult:
            with lock:
                self.active += 1
                self.maximum = max(self.maximum, self.active)
            try:
                barrier.wait()
                with database.session() as session:
                    assert session.scalar(select(WorkerLeaseRecord.owner_id)) is not None
                    session.rollback()
                    assert TaskQueue(session).claim_next("unrelated-worker", max_active=5) is None
                return super().infer(prompt, **kwargs)
            finally:
                with lock:
                    self.active -= 1

        def stop(self) -> None:
            assert self.active == 0
            super().stop()

    provider = ParallelProvider("Mars")
    worker = ExperimentWorker(
        database,
        Settings(_env_file=None),
        provider_factory=lambda *_: provider,
        capacity_provider=lambda *_: CapacityDecision(5, "deterministic test capacity"),
        fingerprint_cache_dir=tmp_path / "cache",
    )
    assert worker.run(experiment_id) == 10
    assert provider.maximum == 5
    assert len(provider.started_paths) == 1
    with database.session() as session:
        assert session.scalar(select(func.count()).select_from(EvaluationResultRecord)) == 10
        assert session.scalar(select(WorkerLeaseRecord.owner_id)) is None
        configs = list(session.scalars(select(RuntimeConfiguration)))
        assert len(configs) == 10
        assert {row.parallel_slots for row in configs} == {5}
    manifest = create_manifest(database, experiment_id)
    assert manifest["manifest_schema_version"] == 4
    assert {r["parallel_slots"] for r in manifest["execution"]["runtime_configurations"]} == {5}


@pytest.mark.parametrize("action,expected", [("pause", "paused"), ("cancel", "cancelled")])
def test_parallel_worker_drains_before_pause_or_cancellation(
    tmp_path: Path, action: str, expected: str
) -> None:
    import threading

    from mindtrace.experiments.scheduling import CapacityDecision

    database = _database(tmp_path)
    model = tmp_path / "parallel-control.gguf"
    model.write_bytes(b"parallel control fixture")
    experiment_id = _create_experiment(database, model, tmp_path / "cache", repetitions=10)
    started = threading.Event()
    release = threading.Event()
    lock = threading.Lock()
    errors: list[BaseException] = []

    class BlockingProvider(FakeProvider):
        active = 0

        def infer(self, prompt: str, **kwargs) -> InferenceResult:
            with lock:
                self.active += 1
                if self.active == 3:
                    started.set()
            assert release.wait(10)
            return super().infer(prompt, **kwargs)

    provider = BlockingProvider("Mars")
    worker = ExperimentWorker(
        database,
        Settings(_env_file=None),
        provider_factory=lambda *_: provider,
        capacity_provider=lambda *_: CapacityDecision(3, "test capacity"),
        fingerprint_cache_dir=tmp_path / "cache",
    )

    def run() -> None:
        try:
            worker.run(experiment_id)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert started.wait(10)
        with database.session() as session:
            repository = ExperimentRepository(session)
            getattr(repository, action)(experiment_id)
            session.commit()
    finally:
        release.set()
        thread.join(timeout=15)
    assert not thread.is_alive()
    assert not errors
    _assert_experiment_state(database, experiment_id, expected)
    assert provider.inference_calls == 3
    with database.session() as session:
        assert session.scalar(select(func.count()).select_from(EvaluationResultRecord)) == 3


def test_parallel_retry_uses_a_new_attempt_owner(tmp_path: Path) -> None:
    import threading

    from mindtrace.experiments.scheduling import CapacityDecision
    from mindtrace.persistence.experiment_models import ExecutionAttemptRecord

    database = _database(tmp_path)
    model = tmp_path / "parallel-retry.gguf"
    model.write_bytes(b"parallel retry fixture")
    experiment_id = _create_experiment(
        database, model, tmp_path / "cache", repetitions=3, max_attempts=2
    )
    barrier = threading.Barrier(3, timeout=10)
    lock = threading.Lock()

    class RetryProvider(FakeProvider):
        calls = 0

        def infer(self, prompt: str, **kwargs) -> InferenceResult:
            with lock:
                self.calls += 1
                call = self.calls
            if call <= 3:
                barrier.wait()
            if call == 1:
                raise InferenceError("retry one parallel request")
            return super().infer(prompt, **kwargs)

    provider = RetryProvider("Mars")
    worker = ExperimentWorker(
        database,
        Settings(_env_file=None),
        provider_factory=lambda *_: provider,
        capacity_provider=lambda *_: CapacityDecision(3, "test capacity"),
        fingerprint_cache_dir=tmp_path / "cache",
    )
    assert worker.run(experiment_id) == 4
    _assert_experiment_state(database, experiment_id, "completed")
    with database.session() as session:
        attempts = list(session.scalars(select(ExecutionAttemptRecord)))
        repeated = next(
            task
            for task in ExperimentRepository(session).tasks(experiment_id)
            if task.attempt_count == 2
        )
        owners = [a.owner_id for a in attempts if a.task_id == repeated.id]
        assert len(set(owners)) == 2
        assert session.scalar(select(func.count()).select_from(EvaluationResultRecord)) == 3


def test_parallel_startup_failure_retries_without_stopping_worker(tmp_path: Path) -> None:
    from mindtrace.experiments.scheduling import CapacityDecision

    database = _database(tmp_path)
    model = tmp_path / "startup.gguf"
    model.write_bytes(b"startup retry fixture")
    experiment_id = _create_experiment(
        database, model, tmp_path / "cache", repetitions=3, max_attempts=2
    )

    class StartupProvider(FakeProvider):
        starts = 0

        def start(self, model_path: Path) -> None:
            self.starts += 1
            if self.starts == 1:
                raise InferenceError("transient startup failure")
            super().start(model_path)

    provider = StartupProvider("Mars")
    worker = ExperimentWorker(
        database,
        Settings(_env_file=None),
        provider_factory=lambda *_: provider,
        capacity_provider=lambda *_: CapacityDecision(3, "test capacity"),
        fingerprint_cache_dir=tmp_path / "cache",
    )
    assert worker.run(experiment_id) == 4
    assert provider.inference_calls == 3
    _assert_experiment_state(database, experiment_id, "completed")
