from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import or_, select, update
from sqlalchemy.orm import Session

from mindtrace.domain.experiments import (
    ExperimentState,
    TaskState,
    transition_experiment,
    transition_task,
)
from mindtrace.inference.llama import InferenceResult
from mindtrace.persistence.database import (
    ExecutionTelemetry,
    InferenceRequest,
    InferenceResponse,
    RuntimeConfiguration,
)
from mindtrace.persistence.experiment_models import (
    EvaluationResultRecord,
    ExecutionAttemptRecord,
    ExecutionTaskRecord,
    ExperimentEventRecord,
    ExperimentRecord,
    WorkerLeaseRecord,
)
from mindtrace.persistence.experiment_repositories import ExperimentRepository


class WorkerLeaseLostError(RuntimeError):
    pass


class TaskQueue:
    ACTIVE_STATES = ("claimed", "running", "evaluating")

    def __init__(self, session: Session, *, keep_worker_lease: bool = False) -> None:
        self.session = session
        self.keep_worker_lease = keep_worker_lease

    def claim_next(
        self,
        worker_id: str,
        *,
        lease_seconds: float = 60.0,
        experiment_id: str | None = None,
        max_active: int = 1,
        model_id: str | None = None,
    ) -> str | None:
        if not 1 <= max_active <= 5:
            raise ValueError("max_active must be between one and five")
        now = datetime.now(UTC)
        now_epoch = now.timestamp()
        with self.session.begin():
            lease_id = self.session.scalar(
                update(WorkerLeaseRecord)
                .where(
                    WorkerLeaseRecord.id == 1,
                    or_(
                        WorkerLeaseRecord.owner_id == worker_id,
                        WorkerLeaseRecord.expires_at.is_(None),
                        WorkerLeaseRecord.expires_at <= now_epoch,
                    ),
                )
                .values(
                    owner_id=worker_id,
                    expires_at=now_epoch + lease_seconds,
                    heartbeat_at=now,
                )
                .returning(WorkerLeaseRecord.id)
            )
            if lease_id != 1:
                return None
            self._recover_expired(now, now_epoch)
            self._enforce_time_budgets(now)
            active = list(
                self.session.scalars(
                    select(ExecutionTaskRecord).where(
                        ExecutionTaskRecord.state.in_(self.ACTIVE_STATES),
                        ExecutionTaskRecord.lease_expires_at > now_epoch,
                    )
                )
            )
            if len(active) >= max_active or any(task.worker_id != worker_id for task in active):
                return None
            query = (
                select(ExecutionTaskRecord)
                .join(ExperimentRecord, ExperimentRecord.id == ExecutionTaskRecord.experiment_id)
                .where(
                    ExecutionTaskRecord.state.in_(["pending", "retryable_failure"]),
                    ExecutionTaskRecord.next_attempt_at <= now_epoch,
                    ExperimentRecord.state.in_(
                        [ExperimentState.QUEUED.value, ExperimentState.RUNNING.value]
                    ),
                    ExperimentRecord.cancellation_requested.is_(False),
                    ExperimentRecord.pause_requested.is_(False),
                )
                .order_by(ExecutionTaskRecord.ordinal)
                .limit(1)
            )
            if experiment_id is not None:
                query = query.where(ExecutionTaskRecord.experiment_id == experiment_id)
            if model_id is not None:
                query = query.where(ExecutionTaskRecord.model_id == model_id)
            if active:
                query = query.where(
                    ExecutionTaskRecord.model_id == active[0].model_id,
                    ExecutionTaskRecord.experiment_id == active[0].experiment_id,
                )
            task = self.session.scalar(query)
            if task is None:
                self._release_lease(worker_id)
                self.session.flush()
                for current_experiment in self.session.scalars(
                    select(ExperimentRecord).where(
                        ExperimentRecord.state.in_(
                            [
                                ExperimentState.RUNNING.value,
                                ExperimentState.PAUSING.value,
                                ExperimentState.CANCELLING.value,
                            ]
                        )
                    )
                ):
                    repository = ExperimentRepository(self.session)
                    if current_experiment.state == ExperimentState.PAUSING.value:
                        repository.pause_if_idle(current_experiment.id)
                    else:
                        repository.refresh_terminal_state(current_experiment.id)
                return None
            task_experiment = self.session.get(ExperimentRecord, task.experiment_id)
            if task_experiment is None:
                raise RuntimeError(f"task references missing experiment: {task.experiment_id}")
            ExperimentRepository(self.session).require_compatible_methodology(task_experiment)
            previous_owner = self.session.scalar(
                select(ExecutionAttemptRecord.id)
                .where(
                    ExecutionAttemptRecord.task_id == task.id,
                    ExecutionAttemptRecord.owner_id == worker_id,
                )
                .limit(1)
            )
            if previous_owner is not None:
                raise WorkerLeaseLostError(
                    f"owner {worker_id} cannot reclaim an earlier task attempt; use a new owner ID"
                )
            task.state = transition_task(TaskState(task.state), TaskState.CLAIMED).value
            task.attempt_count += 1
            task.worker_id = worker_id
            task.lease_expires_at = now_epoch + lease_seconds
            task.updated_at = now
            if task.started_at is None:
                task.started_at = now
            self.session.add(
                ExecutionAttemptRecord(
                    task_id=task.id,
                    attempt_number=task.attempt_count,
                    owner_id=worker_id,
                    state=TaskState.CLAIMED.value,
                    started_at=now,
                )
            )
            task_experiment = self.session.get(ExperimentRecord, task.experiment_id)
            if task_experiment is None:
                raise RuntimeError(f"task references missing experiment: {task.experiment_id}")
            if task_experiment.state == ExperimentState.QUEUED.value:
                task_experiment.state = transition_experiment(
                    ExperimentState.QUEUED,
                    ExperimentState.RUNNING,
                ).value
                task_experiment.started_at = now
            task_experiment.updated_at = now
            self.session.add(
                ExperimentEventRecord(
                    experiment_id=task_experiment.id,
                    event_type="task.claimed",
                    payload={"task_id": task.id, "worker_id": worker_id},
                    occurred_at=now,
                )
            )
            return task.id

    def heartbeat(self, worker_id: str, task_id: str, *, lease_seconds: float = 60.0) -> None:
        now = datetime.now(UTC)
        now_epoch = now.timestamp()
        with self.session.begin():
            lease_id = self.session.scalar(
                update(WorkerLeaseRecord)
                .where(
                    WorkerLeaseRecord.id == 1,
                    WorkerLeaseRecord.owner_id == worker_id,
                    WorkerLeaseRecord.expires_at > now_epoch,
                )
                .values(
                    expires_at=now_epoch + lease_seconds,
                    heartbeat_at=now,
                )
                .returning(WorkerLeaseRecord.id)
            )
            updated_task_id = self.session.scalar(
                update(ExecutionTaskRecord)
                .where(
                    ExecutionTaskRecord.id == task_id,
                    ExecutionTaskRecord.worker_id == worker_id,
                    ExecutionTaskRecord.state.in_(self.ACTIVE_STATES),
                    ExecutionTaskRecord.lease_expires_at > now_epoch,
                )
                .values(
                    lease_expires_at=now_epoch + lease_seconds,
                    updated_at=now,
                )
                .returning(ExecutionTaskRecord.id)
            )
            if lease_id != 1 or updated_task_id != task_id:
                raise WorkerLeaseLostError(
                    f"worker {worker_id} no longer owns task lease {task_id}"
                )

    def mark_running(self, worker_id: str, task_id: str) -> None:
        now = datetime.now(UTC)
        with self.session.begin():
            task = self._owned_task(worker_id, task_id)
            task.state = transition_task(TaskState(task.state), TaskState.RUNNING).value
            task.updated_at = now
            attempt = self._attempt(task)
            attempt.state = TaskState.RUNNING.value

    def mark_cancelled(self, worker_id: str, task_id: str) -> None:
        now = datetime.now(UTC)
        with self.session.begin():
            task = self._owned_task(worker_id, task_id)
            task.state = transition_task(TaskState(task.state), TaskState.CANCELLED).value
            task.worker_id = None
            task.lease_expires_at = None
            task.updated_at = now
            task.finished_at = now
            attempt = self._attempt(task)
            attempt.state = TaskState.CANCELLED.value
            attempt.finished_at = now
            self._release_lease(worker_id)
            self.session.flush()
            ExperimentRepository(self.session).refresh_terminal_state(task.experiment_id)

    def persist_request(
        self,
        worker_id: str,
        task_id: str,
        *,
        request_id: str,
        model_id: str,
        prompt: str,
        generation_config: dict[str, Any],
    ) -> None:
        now = datetime.now(UTC)
        with self.session.begin():
            task = self._owned_task(worker_id, task_id)
            if task.state != TaskState.RUNNING.value:
                raise ValueError(f"task {task_id} is not running")
            self.session.add(
                InferenceRequest(
                    id=request_id,
                    model_id=model_id,
                    prompt=prompt,
                    generation_config=generation_config,
                    created_at=now,
                )
            )
            self.session.flush()
            attempt = self._attempt(task)
            attempt.request_id = request_id

    def resume_evaluation(self, worker_id: str, task_id: str) -> int:
        now = datetime.now(UTC)
        with self.session.begin():
            task = self._owned_task(worker_id, task_id)
            if task.inference_response_id is None:
                raise ValueError(f"task {task_id} has no saved inference response")
            task.state = transition_task(TaskState(task.state), TaskState.EVALUATING).value
            task.updated_at = now
            self._attempt(task).state = TaskState.EVALUATING.value
            return task.inference_response_id

    def persist_inference(
        self,
        worker_id: str,
        task_id: str,
        result: InferenceResult,
        *,
        runtime_version: str | None,
        cpu_fallback: bool | None,
        server_url: str,
        binary_path: str | None,
        gpu_layers: int,
        context_size: int,
        parallel_slots: int | None = None,
        server_context_size: int | None = None,
    ) -> int:
        now = datetime.now(UTC)
        with self.session.begin():
            task = self._owned_task(worker_id, task_id)
            if task.state != TaskState.RUNNING.value:
                raise ValueError(f"task {task_id} is not running")
            attempt = self._attempt(task)
            if attempt.request_id is None:
                raise ValueError(f"task {task_id} has no persisted inference request")
            response = InferenceResponse(
                request_id=attempt.request_id,
                content=result.content,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                duration_seconds=result.duration_seconds,
                first_token_seconds=result.first_token_seconds,
                throughput=result.throughput,
                raw=result.raw,
                created_at=now,
            )
            self.session.add(response)
            self.session.flush()
            task.state = transition_task(TaskState.RUNNING, TaskState.EVALUATING).value
            task.inference_response_id = response.id
            task.updated_at = now
            attempt.state = TaskState.EVALUATING.value
            self.session.add(
                ExecutionTelemetry(
                    request_id=attempt.request_id,
                    runtime_version=runtime_version,
                    cpu_fallback=cpu_fallback,
                    available_memory_bytes=None,
                    error_class=None,
                    error_message=None,
                    created_at=now,
                )
            )
            self.session.add(
                RuntimeConfiguration(
                    request_id=attempt.request_id,
                    server_url=server_url,
                    binary_path=binary_path,
                    runtime_version=runtime_version,
                    gpu_layers=gpu_layers,
                    context_size=context_size,
                    parallel_slots=parallel_slots,
                    server_context_size=server_context_size,
                    created_at=now,
                )
            )
            return int(response.id)

    def record_inference_error(
        self,
        worker_id: str,
        task_id: str,
        error: Exception,
        *,
        runtime_version: str | None,
        cpu_fallback: bool | None,
        server_url: str,
        binary_path: str | None,
        gpu_layers: int,
        context_size: int,
        parallel_slots: int | None = None,
        server_context_size: int | None = None,
    ) -> None:
        now = datetime.now(UTC)
        with self.session.begin():
            task = self._owned_task(worker_id, task_id)
            request_id = self._attempt(task).request_id
            if request_id is None:
                return
            self.session.add(
                ExecutionTelemetry(
                    request_id=request_id,
                    runtime_version=runtime_version,
                    cpu_fallback=cpu_fallback,
                    available_memory_bytes=None,
                    error_class=type(error).__name__,
                    error_message=str(error)[:4000],
                    created_at=now,
                )
            )
            self.session.add(
                RuntimeConfiguration(
                    request_id=request_id,
                    server_url=server_url,
                    binary_path=binary_path,
                    runtime_version=runtime_version,
                    gpu_layers=gpu_layers,
                    context_size=context_size,
                    parallel_slots=parallel_slots,
                    server_context_size=server_context_size,
                    created_at=now,
                )
            )

    def mark_evaluating(self, worker_id: str, task_id: str, response_id: int) -> None:
        now = datetime.now(UTC)
        with self.session.begin():
            task = self._owned_task(worker_id, task_id)
            if task.state != TaskState.RUNNING.value:
                raise ValueError(f"task {task_id} is not running")
            task.state = transition_task(TaskState.RUNNING, TaskState.EVALUATING).value
            task.inference_response_id = response_id
            task.updated_at = now

    def record_evaluation_methodology(
        self, worker_id: str, task_id: str, version: str | None
    ) -> None:
        with self.session.begin():
            task = self._owned_task(worker_id, task_id)
            if task.state != TaskState.EVALUATING.value:
                raise ValueError(f"task {task_id} is not evaluating")
            self._attempt(task).evaluator_version = version

    def complete(
        self,
        worker_id: str,
        task_id: str,
        *,
        evaluator: str,
        outcome: str,
        score: float | None,
        extracted_answer: str | None,
        evidence: list[str],
        details: dict[str, Any],
        evaluator_version: str | None = None,
    ) -> None:
        now = datetime.now(UTC)
        with self.session.begin():
            task = self._owned_task(worker_id, task_id)
            if task.state != TaskState.EVALUATING.value or task.inference_response_id is None:
                raise ValueError(f"task {task_id} has no persisted inference response to evaluate")
            result = self.session.scalar(
                select(EvaluationResultRecord).where(EvaluationResultRecord.task_id == task_id)
            )
            values = {
                "evaluator": evaluator,
                "evaluator_version": evaluator_version,
                "outcome": outcome,
                "score": score,
                "extracted_answer": extracted_answer,
                "evidence": evidence,
                "details": details,
                "response_id": task.inference_response_id,
                "created_at": now,
            }
            if result is None:
                self.session.add(EvaluationResultRecord(task_id=task_id, **values))
            else:
                for key, value in values.items():
                    setattr(result, key, value)
            task.state = transition_task(TaskState.EVALUATING, TaskState.SUCCEEDED).value
            task.error_class = None
            task.error_message = None
            task.worker_id = None
            task.lease_expires_at = None
            task.updated_at = now
            task.finished_at = now
            attempt = self._attempt(task)
            attempt.state = TaskState.SUCCEEDED.value
            attempt.evaluator_version = evaluator_version
            attempt.finished_at = now
            self._release_lease(worker_id)
            self.session.flush()
            ExperimentRepository(self.session).refresh_terminal_state(task.experiment_id)

    def fail(
        self,
        worker_id: str,
        task_id: str,
        error: Exception,
        *,
        initial_backoff_seconds: float,
        max_backoff_seconds: float,
    ) -> None:
        now = datetime.now(UTC)
        with self.session.begin():
            task = self._owned_task(worker_id, task_id)
            target = (
                TaskState.RETRYABLE_FAILURE
                if task.attempt_count < task.max_attempts
                else TaskState.PERMANENT_FAILURE
            )
            task.state = transition_task(TaskState(task.state), target).value
            task.error_class = type(error).__name__
            task.error_message = str(error)[:4000]
            task.worker_id = None
            task.lease_expires_at = None
            task.updated_at = now
            task.next_attempt_at = now.timestamp() + min(
                initial_backoff_seconds * (2 ** max(0, task.attempt_count - 1)),
                max_backoff_seconds,
            )
            if target == TaskState.PERMANENT_FAILURE:
                task.finished_at = now
            attempt = self._attempt(task)
            attempt.state = target.value
            attempt.error_class = task.error_class
            attempt.error_message = task.error_message
            attempt.finished_at = now
            self._release_lease(worker_id)
            self.session.add(
                ExperimentEventRecord(
                    experiment_id=task.experiment_id,
                    event_type=f"task.{target.value}",
                    payload={
                        "task_id": task_id,
                        "error_class": task.error_class,
                        "error_message": task.error_message,
                    },
                    occurred_at=now,
                )
            )
            self.session.flush()
            ExperimentRepository(self.session).refresh_terminal_state(task.experiment_id)

    def get_task(self, task_id: str) -> ExecutionTaskRecord | None:
        return self.session.get(ExecutionTaskRecord, task_id)

    def _recover_expired(self, now: datetime, now_epoch: float) -> None:
        expired = list(
            self.session.scalars(
                select(ExecutionTaskRecord).where(
                    ExecutionTaskRecord.state.in_(self.ACTIVE_STATES),
                    ExecutionTaskRecord.lease_expires_at <= now_epoch,
                )
            )
        )
        for task in expired:
            target = (
                TaskState.RETRYABLE_FAILURE
                if task.attempt_count < task.max_attempts
                else TaskState.PERMANENT_FAILURE
            )
            task.state = transition_task(TaskState(task.state), target).value
            task.error_class = "WorkerLeaseExpiredError"
            task.error_message = "worker lease expired before task completion"
            task.worker_id = None
            task.lease_expires_at = None
            task.next_attempt_at = now_epoch
            task.updated_at = now
            if target == TaskState.PERMANENT_FAILURE:
                task.finished_at = now
            attempt = self.session.scalar(
                select(ExecutionAttemptRecord).where(
                    ExecutionAttemptRecord.task_id == task.id,
                    ExecutionAttemptRecord.attempt_number == task.attempt_count,
                )
            )
            if attempt is not None:
                attempt.state = target.value
                attempt.error_class = task.error_class
                attempt.error_message = task.error_message
                attempt.finished_at = now

    def _enforce_time_budgets(self, now: datetime) -> None:
        experiments = list(
            self.session.scalars(
                select(ExperimentRecord).where(
                    ExperimentRecord.state.in_(
                        [ExperimentState.QUEUED.value, ExperimentState.RUNNING.value]
                    ),
                    ExperimentRecord.execution_time_budget_seconds.is_not(None),
                    ExperimentRecord.started_at.is_not(None),
                )
            )
        )
        for experiment in experiments:
            started_at = experiment.started_at
            if started_at is None:
                continue
            if started_at.tzinfo is None:
                started_at = started_at.replace(tzinfo=UTC)
            elapsed = (now - started_at).total_seconds()
            budget = experiment.execution_time_budget_seconds
            if budget is None or elapsed < budget:
                continue
            for task in self.session.scalars(
                select(ExecutionTaskRecord).where(
                    ExecutionTaskRecord.experiment_id == experiment.id,
                    ExecutionTaskRecord.state.in_(["pending", "retryable_failure"]),
                )
            ):
                task.state = transition_task(
                    TaskState(task.state),
                    TaskState.PERMANENT_FAILURE,
                ).value
                task.error_class = "ExecutionTimeBudgetExceeded"
                task.error_message = "experiment execution time budget elapsed"
                task.updated_at = now
                task.finished_at = now
            experiment.failure_summary = "experiment execution time budget elapsed"
            experiment.updated_at = now
            self.session.add(
                ExperimentEventRecord(
                    experiment_id=experiment.id,
                    event_type="experiment.time_budget_exceeded",
                    payload={"elapsed_seconds": elapsed, "budget_seconds": budget},
                    occurred_at=now,
                )
            )
            ExperimentRepository(self.session).refresh_terminal_state(experiment.id)

    def _owned_task(self, worker_id: str, task_id: str) -> ExecutionTaskRecord:
        task = self.session.get(ExecutionTaskRecord, task_id)
        if task is None:
            raise ValueError(f"unknown execution task ID: {task_id}")
        if task.worker_id != worker_id or task.state not in self.ACTIVE_STATES:
            raise WorkerLeaseLostError(f"worker {worker_id} does not own active task {task_id}")
        now_epoch = datetime.now(UTC).timestamp()
        lease = self.session.get(WorkerLeaseRecord, 1)
        if (
            lease is None
            or lease.owner_id != worker_id
            or lease.expires_at is None
            or lease.expires_at <= now_epoch
            or task.lease_expires_at is None
            or task.lease_expires_at <= now_epoch
        ):
            raise WorkerLeaseLostError(
                f"worker {worker_id} has an expired lease for task {task_id}"
            )
        return task

    def _attempt(self, task: ExecutionTaskRecord) -> ExecutionAttemptRecord:
        attempt = self.session.scalar(
            select(ExecutionAttemptRecord).where(
                ExecutionAttemptRecord.task_id == task.id,
                ExecutionAttemptRecord.attempt_number == task.attempt_count,
            )
        )
        if attempt is None:
            raise RuntimeError(f"task {task.id} has no matching execution attempt")
        return attempt

    def rotate_idle_owner(self, old_owner: str, new_owner: str) -> None:
        with self.session.begin():
            active = self.session.scalar(
                select(ExecutionTaskRecord.id)
                .where(
                    ExecutionTaskRecord.worker_id == old_owner,
                    ExecutionTaskRecord.state.in_(self.ACTIVE_STATES),
                )
                .limit(1)
            )
            if active is None:
                self.session.execute(
                    update(WorkerLeaseRecord)
                    .where(
                        WorkerLeaseRecord.id == 1,
                        WorkerLeaseRecord.owner_id == old_owner,
                    )
                    .values(owner_id=new_owner)
                )

    def release_idle_owner(self, worker_id: str) -> None:
        with self.session.begin():
            self._release_lease(worker_id)

    def _release_lease(self, worker_id: str) -> None:
        self.session.flush()
        active = self.session.scalar(
            select(ExecutionTaskRecord.id)
            .where(
                ExecutionTaskRecord.worker_id == worker_id,
                ExecutionTaskRecord.state.in_(self.ACTIVE_STATES),
            )
            .limit(1)
        )
        if active is not None or self.keep_worker_lease:
            return
        self.session.execute(
            update(WorkerLeaseRecord)
            .where(
                WorkerLeaseRecord.id == 1,
                WorkerLeaseRecord.owner_id == worker_id,
            )
            .values(owner_id=None, expires_at=None, heartbeat_at=datetime.now(UTC))
        )
