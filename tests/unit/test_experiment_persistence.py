from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import select, update

from mindtrace.experiments.datasets import (
    DatasetSnapshot,
    load_jsonl,
)
from mindtrace.experiments.planner import ExperimentPlan, plan_experiment
from mindtrace.experiments.specification import ExperimentSpecification
from mindtrace.persistence.database import Database, ModelRecord
from mindtrace.persistence.experiment_models import (
    DatasetVersion,
    ExecutionAttemptRecord,
    ExecutionTaskRecord,
    ExperimentEventRecord,
    ExperimentRecord,
    WorkerLeaseRecord,
)
from mindtrace.persistence.experiment_repositories import (
    DatasetVersionConflictError,
    ExperimentRepository,
)
from mindtrace.persistence.task_queue import TaskQueue

ROOT = Path(__file__).resolve().parents[2]
SEED_DATASET = ROOT / "datasets" / "seed" / "core-v1.jsonl"


@pytest.fixture
def migrated_database(tmp_path: Path) -> Database:
    database_url = f"sqlite:///{tmp_path / 'experiments.db'}"
    project_root = Path(__file__).resolve().parents[2]
    config = Config(str(project_root / "alembic.ini"))
    config.set_main_option("script_location", str(project_root / "migrations"))
    config.attributes["database_url"] = database_url
    command.upgrade(config, "head")
    return Database(database_url)


def _experiment_plan(
    dataset: DatasetSnapshot,
    *,
    execution_time_budget_seconds: float | None = None,
) -> tuple[ExperimentSpecification, ExperimentPlan]:
    specification_data: dict[str, object] = {
        "spec_version": 1,
        "name": "Persistence test",
        "dataset_id": dataset.dataset_id,
        "dataset_version": dataset.version,
        "case_ids": ["fact-001"],
        "model_ids": ["model-a"],
        "seed": 12,
        "repetitions": 1,
    }
    if execution_time_budget_seconds is not None:
        specification_data["execution_time_budget_seconds"] = execution_time_budget_seconds
    specification = ExperimentSpecification.model_validate(specification_data)
    plan = plan_experiment(specification, dataset, {"model-a": "sha256:model-a"})
    return specification, plan


def _register_model(database: Database) -> None:
    with database.session() as session:
        session.add(
            ModelRecord(
                id="model-a",
                path="/models/model-a.gguf",
                filename="model-a.gguf",
                file_size=10,
                architecture="test",
                quantization="Q4",
                parameter_count=None,
                context_length=1024,
                chat_template_available=False,
                compatibility="test",
                fingerprint="sha256:model-a",
                is_multimodal_projector=False,
                discovered_at=datetime.now(UTC),
            )
        )
        session.commit()


def test_persists_immutable_dataset_and_full_experiment_plan(
    migrated_database: Database,
) -> None:
    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    specification, plan = _experiment_plan(dataset)
    _register_model(migrated_database)

    with migrated_database.session() as session:
        experiment_id = ExperimentRepository(session).create(
            specification,
            dataset,
            plan,
        )
        session.commit()

    with migrated_database.session() as session:
        dataset_record = session.get(DatasetVersion, ("core", "1.0.0"))
        experiment = session.get(ExperimentRecord, experiment_id)
        tasks = list(
            session.scalars(
                select(ExecutionTaskRecord).where(
                    ExecutionTaskRecord.experiment_id == experiment_id
                )
            )
        )
        assert dataset_record is not None
        assert dataset_record.fingerprint == dataset.fingerprint()
        assert dataset_record.case_count == 48
        assert experiment is not None
        assert experiment.state == "validated"
        assert len(tasks) == 1
        assert tasks[0].state == "pending"

        changed = dataset.model_copy(update={"version": "1.0.0", "cases": (dataset.cases[1],)})
        with pytest.raises(DatasetVersionConflictError, match="different content"):
            ExperimentRepository(session).register_dataset(changed)


def test_task_claim_is_single_worker_and_expired_lease_recovers(
    migrated_database: Database,
) -> None:
    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    specification, plan = _experiment_plan(dataset)
    _register_model(migrated_database)
    with migrated_database.session() as session:
        repository = ExperimentRepository(session)
        experiment_id = repository.create(
            specification,
            dataset,
            plan,
        )
        repository.queue(experiment_id)
        session.commit()

    with migrated_database.session() as session:
        task_id = TaskQueue(session).claim_next(
            "worker-a",
            lease_seconds=30,
            experiment_id=experiment_id,
        )
        assert task_id is not None
    with migrated_database.session() as session:
        assert TaskQueue(session).claim_next("worker-b", experiment_id=experiment_id) is None

    with migrated_database.session() as session:
        TaskQueue(session).mark_running("worker-a", task_id)
        TaskQueue(session).heartbeat("worker-a", task_id, lease_seconds=30)
        session.commit()
    with migrated_database.session() as session:
        session.execute(
            update(WorkerLeaseRecord).where(WorkerLeaseRecord.id == 1).values(expires_at=0)
        )
        session.execute(
            update(ExecutionTaskRecord)
            .where(ExecutionTaskRecord.id == task_id)
            .values(lease_expires_at=0)
        )
        session.commit()

    with migrated_database.session() as session:
        recovered_id = TaskQueue(session).claim_next(
            "worker-b",
            lease_seconds=30,
            experiment_id=experiment_id,
        )
        assert recovered_id == task_id
        task = session.get(ExecutionTaskRecord, task_id)
        assert task is not None
        assert task.attempt_count == 2
        assert task.state == "claimed"
    with migrated_database.session() as session:
        attempts = list(
            session.scalars(
                select(ExecutionAttemptRecord)
                .where(ExecutionAttemptRecord.task_id == task_id)
                .order_by(ExecutionAttemptRecord.id)
            )
        )
        assert len(attempts) == 2
        assert attempts[0].state == "retryable_failure"


def test_pause_resume_and_cancel_lifecycle_persists_task_transitions(
    migrated_database: Database,
) -> None:
    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    specification, plan = _experiment_plan(dataset)
    _register_model(migrated_database)
    with migrated_database.session() as session:
        repository = ExperimentRepository(session)
        experiment_id = repository.create(specification, dataset, plan)
        repository.queue(experiment_id)
        repository.pause(experiment_id)
        experiment = repository.get(experiment_id)
        assert experiment is not None
        assert experiment.state == "paused"
        assert experiment.pause_requested

        repository.resume(experiment_id)
        experiment = repository.get(experiment_id)
        assert experiment is not None
        assert experiment.state == "queued"
        assert not experiment.pause_requested

        repository.cancel(experiment_id)
        session.commit()

    with migrated_database.session() as session:
        experiment = session.get(ExperimentRecord, experiment_id)
        task = session.scalar(select(ExecutionTaskRecord))
        events = list(
            session.scalars(
                select(ExperimentEventRecord).where(
                    ExperimentEventRecord.experiment_id == experiment_id
                )
            )
        )
        assert experiment is not None
        assert experiment.state == "cancelled"
        assert experiment.cancellation_requested
        assert task is not None
        assert task.state == "cancelled"
        assert {event.event_type for event in events} >= {
            "experiment.queued",
            "experiment.pause_requested",
            "experiment.resumed",
            "experiment.cancel_requested",
        }


def test_elapsed_time_budget_fails_pending_tasks_and_finishes_experiment(
    migrated_database: Database,
) -> None:
    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    specification, plan = _experiment_plan(
        dataset,
        execution_time_budget_seconds=0.1,
    )
    _register_model(migrated_database)
    with migrated_database.session() as session:
        repository = ExperimentRepository(session)
        experiment_id = repository.create(specification, dataset, plan)
        repository.queue(experiment_id)
        experiment = repository.get(experiment_id)
        assert experiment is not None
        experiment.started_at = datetime.now(UTC) - timedelta(seconds=1)
        session.commit()

    with migrated_database.session() as session:
        assert TaskQueue(session).claim_next("worker-budget", experiment_id=experiment_id) is None

    with migrated_database.session() as session:
        experiment = session.get(ExperimentRecord, experiment_id)
        task = session.scalar(select(ExecutionTaskRecord))
        event = session.scalar(
            select(ExperimentEventRecord).where(
                ExperimentEventRecord.experiment_id == experiment_id,
                ExperimentEventRecord.event_type == "experiment.time_budget_exceeded",
            )
        )
        assert experiment is not None
        assert experiment.state == "completed_with_errors"
        assert experiment.completed_at is not None
        assert task is not None
        assert task.state == "permanent_failure"
        assert task.error_class == "ExecutionTimeBudgetExceeded"
        assert event is not None
