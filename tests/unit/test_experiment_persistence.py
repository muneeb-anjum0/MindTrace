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
from mindtrace.inference.llama import InferenceResult
from mindtrace.persistence.database import Database, ModelRecord
from mindtrace.persistence.experiment_models import (
    DatasetVersion,
    EvaluationResultRecord,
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
from mindtrace.persistence.task_queue import TaskQueue, WorkerLeaseLostError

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


def test_expired_worker_cannot_heartbeat_or_complete_stale_attempt(
    migrated_database: Database,
) -> None:
    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    specification, plan = _experiment_plan(dataset)
    _register_model(migrated_database)
    with migrated_database.session() as session:
        repository = ExperimentRepository(session)
        experiment_id = repository.create(specification, dataset, plan)
        repository.queue(experiment_id)
        session.commit()

    with migrated_database.session() as session:
        queue = TaskQueue(session)
        task_id = queue.claim_next("worker-a", lease_seconds=30, experiment_id=experiment_id)
        assert task_id is not None
    with migrated_database.session() as session:
        queue = TaskQueue(session)
        queue.mark_running("worker-a", task_id)
        queue.persist_request(
            "worker-a",
            task_id,
            request_id="stale-request",
            model_id="model-a",
            prompt="Which planet?",
            generation_config={"max_tokens": 1},
        )
        response_id = queue.persist_inference(
            "worker-a",
            task_id,
            InferenceResult(
                request_id="stale-request",
                content="Mars",
                prompt_tokens=1,
                completion_tokens=1,
                duration_seconds=0.1,
                first_token_seconds=None,
                throughput=10.0,
                raw={},
            ),
            runtime_version="fake-runtime 1.0",
            cpu_fallback=True,
            server_url="http://127.0.0.1:8080",
            binary_path=None,
            gpu_layers=0,
            context_size=1024,
        )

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
        with pytest.raises(WorkerLeaseLostError, match="no longer owns task lease"):
            TaskQueue(session).heartbeat("worker-a", task_id)
    with migrated_database.session() as session:
        with pytest.raises(WorkerLeaseLostError, match="expired lease"):
            TaskQueue(session).complete(
                "worker-a",
                task_id,
                evaluator="accepted_answer",
                outcome="correct",
                score=1.0,
                extracted_answer="Mars",
                evidence=[],
                details={},
            )

    with migrated_database.session() as session:
        assert (
            TaskQueue(session).claim_next(
                "worker-b",
                lease_seconds=30,
                experiment_id=experiment_id,
            )
            == task_id
        )
    with migrated_database.session() as session:
        task = session.get(ExecutionTaskRecord, task_id)
        assert task is not None
        assert task.state == "claimed"
        assert task.attempt_count == 2
        assert task.inference_response_id == response_id
        assert session.scalar(select(EvaluationResultRecord)) is None


def test_queue_rejects_invalid_progress_and_persists_retryable_runtime_errors(
    migrated_database: Database,
) -> None:
    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    specification, plan = _experiment_plan(dataset)
    _register_model(migrated_database)
    with migrated_database.session() as session:
        repository = ExperimentRepository(session)
        experiment_id = repository.create(specification, dataset, plan)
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
        queue = TaskQueue(session)
        with pytest.raises(ValueError, match="is not running"):
            queue.persist_request(
                "worker-a",
                task_id,
                request_id="not-running",
                model_id="model-a",
                prompt="Which planet?",
                generation_config={"max_tokens": 1},
            )
        with pytest.raises(ValueError, match="no saved inference response"):
            queue.resume_evaluation("worker-a", task_id)
        queue.mark_running("worker-a", task_id)
        queue.persist_request(
            "worker-a",
            task_id,
            request_id="failed-request",
            model_id="model-a",
            prompt="Which planet?",
            generation_config={"max_tokens": 1},
        )
        queue.record_inference_error(
            "worker-a",
            task_id,
            RuntimeError("runtime unavailable"),
            runtime_version="fake-runtime 1.0",
            cpu_fallback=False,
            server_url="http://127.0.0.1:8080",
            binary_path=None,
            gpu_layers=0,
            context_size=1024,
        )
        queue.fail(
            "worker-a",
            task_id,
            RuntimeError("runtime unavailable"),
            initial_backoff_seconds=10,
            max_backoff_seconds=60,
        )

    with migrated_database.session() as session:
        task = session.get(ExecutionTaskRecord, task_id)
        assert task is not None
        assert task.state == "retryable_failure"
        assert task.error_class == "RuntimeError"
        assert task.next_attempt_at > datetime.now(UTC).timestamp()
        telemetry = session.scalar(select(ExecutionAttemptRecord))
        assert telemetry is not None
        assert telemetry.state == "retryable_failure"
    with migrated_database.session() as session:
        assert (
            TaskQueue(session).claim_next(
                "worker-b",
                lease_seconds=30,
                experiment_id=experiment_id,
            )
            is None
        )
        lease = session.get(WorkerLeaseRecord, 1)
        assert lease is not None
        assert lease.owner_id is None


def test_active_worker_can_cancel_task_and_release_lease(migrated_database: Database) -> None:
    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    specification, plan = _experiment_plan(dataset)
    _register_model(migrated_database)
    with migrated_database.session() as session:
        repository = ExperimentRepository(session)
        experiment_id = repository.create(specification, dataset, plan)
        repository.queue(experiment_id)
        session.commit()

    with migrated_database.session() as session:
        task_id = TaskQueue(session).claim_next(
            "worker-cancel",
            lease_seconds=30,
            experiment_id=experiment_id,
        )
        assert task_id is not None
    with migrated_database.session() as session:
        TaskQueue(session).mark_running("worker-cancel", task_id)
    with migrated_database.session() as session:
        ExperimentRepository(session).cancel(experiment_id)
        session.commit()
    with migrated_database.session() as session:
        TaskQueue(session).mark_cancelled("worker-cancel", task_id)

    with migrated_database.session() as session:
        task = session.get(ExecutionTaskRecord, task_id)
        lease = session.get(WorkerLeaseRecord, 1)
        experiment = session.get(ExperimentRecord, experiment_id)
        assert task is not None and task.state == "cancelled"
        assert lease is not None and lease.owner_id is None
        assert experiment is not None and experiment.state == "cancelled"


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


def test_reused_low_level_owner_cannot_reclaim_same_task(
    migrated_database: Database,
) -> None:
    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    specification, plan = _experiment_plan(dataset)
    specification = specification.model_copy(
        update={"retry_policy": specification.retry_policy.model_copy(update={"max_attempts": 2})}
    )
    _register_model(migrated_database)
    with migrated_database.session() as session:
        repository = ExperimentRepository(session)
        experiment_id = repository.create(specification, dataset, plan)
        repository.queue(experiment_id)
        session.commit()
    with migrated_database.session() as session:
        task_id = TaskQueue(session).claim_next("reused-owner", experiment_id=experiment_id)
    assert task_id is not None
    with migrated_database.session() as session:
        task = session.get(ExecutionTaskRecord, task_id)
        lease = session.get(WorkerLeaseRecord, 1)
        assert task is not None and lease is not None
        task.lease_expires_at = 0
        lease.expires_at = 0
        session.commit()
    with migrated_database.session() as session:
        with pytest.raises(WorkerLeaseLostError, match="cannot reclaim"):
            TaskQueue(session).claim_next("reused-owner", experiment_id=experiment_id)
    with migrated_database.session() as session:
        assert TaskQueue(session).claim_next("fresh-owner", experiment_id=experiment_id) == task_id
    with migrated_database.session() as session:
        with pytest.raises(WorkerLeaseLostError):
            TaskQueue(session).mark_running("reused-owner", task_id)


def test_pause_before_claim_and_repeated_resume_are_consistent(migrated_database: Database) -> None:
    from mindtrace.domain.experiments import StateTransitionError

    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    specification, plan = _experiment_plan(dataset)
    _register_model(migrated_database)
    with migrated_database.session() as session:
        repository = ExperimentRepository(session)
        experiment_id = repository.create(specification, dataset, plan)
        repository.queue(experiment_id)
        repository.pause(experiment_id)
        session.commit()
    with migrated_database.session() as session:
        assert (
            TaskQueue(session).claim_next("owner-before-resume", experiment_id=experiment_id)
            is None
        )
    with migrated_database.session() as session:
        repository = ExperimentRepository(session)
        repository.resume(experiment_id)
        session.commit()
    with migrated_database.session() as session:
        with pytest.raises(StateTransitionError):
            ExperimentRepository(session).resume(experiment_id)
    with migrated_database.session() as session:
        assert TaskQueue(session).claim_next("owner-after-resume", experiment_id=experiment_id)


def test_repeated_cancellation_is_rejected_without_losing_tasks(
    migrated_database: Database,
) -> None:
    from mindtrace.domain.experiments import StateTransitionError

    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    specification, plan = _experiment_plan(dataset)
    _register_model(migrated_database)
    with migrated_database.session() as session:
        repository = ExperimentRepository(session)
        experiment_id = repository.create(specification, dataset, plan)
        repository.queue(experiment_id)
        repository.cancel(experiment_id)
        session.commit()
    with migrated_database.session() as session:
        with pytest.raises(StateTransitionError):
            ExperimentRepository(session).cancel(experiment_id)
    with migrated_database.session() as session:
        experiment = session.get(ExperimentRecord, experiment_id)
        tasks = list(session.scalars(select(ExecutionTaskRecord)))
        assert experiment is not None and experiment.state == "cancelled"
        assert tasks and all(task.state == "cancelled" for task in tasks)


def test_pause_refreshes_state_after_worker_claims(migrated_database: Database) -> None:
    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    specification, plan = _experiment_plan(dataset)
    _register_model(migrated_database)
    with migrated_database.session() as session:
        repository = ExperimentRepository(session)
        experiment_id = repository.create(specification, dataset, plan)
        repository.queue(experiment_id)
        session.commit()
    with migrated_database.session() as stale_session:
        stale = stale_session.get(ExperimentRecord, experiment_id)
        assert stale is not None and stale.state == "queued"
        with migrated_database.session() as worker_session:
            task_id = TaskQueue(worker_session).claim_next(
                "pause-race", experiment_id=experiment_id
            )
            assert task_id is not None
        ExperimentRepository(stale_session).pause(experiment_id)
        stale_session.commit()
    with migrated_database.session() as session:
        experiment = session.get(ExperimentRecord, experiment_id)
        task = session.get(ExecutionTaskRecord, task_id)
        assert experiment is not None and experiment.state == "pausing"
        assert task is not None and task.state == "claimed"


def test_repeated_lifecycle_request_refreshes_stale_session(migrated_database: Database) -> None:
    from mindtrace.domain.experiments import StateTransitionError

    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    specification, plan = _experiment_plan(dataset)
    _register_model(migrated_database)
    with migrated_database.session() as session:
        repository = ExperimentRepository(session)
        experiment_id = repository.create(specification, dataset, plan)
        repository.queue(experiment_id)
        session.commit()
    with migrated_database.session() as stale_session:
        stale = stale_session.get(ExperimentRecord, experiment_id)
        assert stale is not None and stale.state == "queued"
        with migrated_database.session() as other_session:
            ExperimentRepository(other_session).cancel(experiment_id)
            other_session.commit()
        with pytest.raises(StateTransitionError):
            ExperimentRepository(stale_session).cancel(experiment_id)
        stale_session.rollback()
    with migrated_database.session() as session:
        experiment = session.get(ExperimentRecord, experiment_id)
        assert experiment is not None and experiment.state == "cancelled"
