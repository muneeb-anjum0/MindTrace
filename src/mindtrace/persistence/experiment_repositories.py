from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from mindtrace.domain.experiments import ExperimentState, transition_experiment
from mindtrace.experiments.datasets import DatasetSnapshot
from mindtrace.experiments.evaluation import EVALUATOR_VERSION
from mindtrace.experiments.mutations import MUTATION_ENGINE_VERSION
from mindtrace.experiments.planner import ExperimentPlan
from mindtrace.experiments.specification import ExperimentSpecification
from mindtrace.persistence.experiment_models import (
    DatasetVersion,
    EvaluationResultRecord,
    ExecutionTaskRecord,
    ExperimentEventRecord,
    ExperimentRecord,
    PromptVariantRecord,
)


class DatasetVersionConflictError(ValueError):
    pass


class MethodologyIncompatibleError(ValueError):
    pass


class ExperimentRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def register_dataset(self, dataset: DatasetSnapshot) -> DatasetVersion:
        fingerprint = dataset.fingerprint()
        self.session.execute(
            sqlite_insert(DatasetVersion)
            .values(
                dataset_id=dataset.dataset_id,
                version=dataset.version,
                fingerprint=fingerprint,
                case_count=len(dataset.cases),
                content=dataset.model_dump(mode="json"),
                created_at=datetime.now(UTC),
            )
            .on_conflict_do_nothing(
                index_elements=[DatasetVersion.dataset_id, DatasetVersion.version]
            )
        )
        record = self.session.get(DatasetVersion, (dataset.dataset_id, dataset.version))
        if record is None:
            raise RuntimeError("registered dataset version could not be loaded")
        if record.fingerprint != fingerprint:
            raise DatasetVersionConflictError(
                f"dataset {dataset.dataset_id}@{dataset.version} already exists "
                "with different content"
            )
        return record

    def create(
        self,
        specification: ExperimentSpecification,
        dataset: DatasetSnapshot,
        plan: ExperimentPlan,
        *,
        over_budget_approved: bool = False,
    ) -> str:
        if plan.dataset_fingerprint != dataset.fingerprint():
            raise ValueError("experiment plan does not match the dataset snapshot")
        if not plan.tasks:
            raise ValueError("cannot persist an empty experiment plan")
        self.register_dataset(dataset)
        experiment_id = uuid.uuid4().hex
        now = datetime.now(UTC)
        model_snapshots = {task.model_id: task.model_fingerprint for task in plan.tasks}
        record = ExperimentRecord(
            id=experiment_id,
            name=specification.name,
            specification=specification.model_dump(mode="json"),
            specification_fingerprint=plan.specification_fingerprint,
            dataset_id=dataset.dataset_id,
            dataset_version=dataset.version,
            dataset_fingerprint=plan.dataset_fingerprint,
            model_snapshots=model_snapshots,
            mutation_engine_version=plan.mutation_engine_version,
            evaluator_version=plan.evaluator_version,
            root_seed=specification.seed,
            state=ExperimentState.VALIDATED.value,
            execution_time_budget_seconds=specification.execution_time_budget_seconds,
            estimated_runtime_seconds=plan.estimated_runtime_seconds,
            runtime_estimate_source=plan.runtime_estimate_source,
            over_budget_approved=over_budget_approved,
            cancellation_requested=False,
            pause_requested=False,
            created_at=now,
            updated_at=now,
        )
        self.session.add(record)
        self.session.flush()
        variant_ids: set[str] = set()
        task_ids: set[str] = set()
        for task in plan.tasks:
            if task.task_id in task_ids:
                raise ValueError(f"experiment plan contains duplicate task ID: {task.task_id}")
            task_ids.add(task.task_id)
            if task.variant.variant_id not in variant_ids:
                variant_ids.add(task.variant.variant_id)
                self.session.execute(
                    sqlite_insert(PromptVariantRecord)
                    .values(
                        id=task.variant.variant_id,
                        case_id=task.variant.case_id,
                        strategy=task.variant.strategy,
                        prompt=task.variant.prompt,
                        seed=task.variant.seed,
                        parameters=task.variant.parameters,
                        meaning_preserving=task.variant.meaning_preserving,
                        created_at=now,
                    )
                    .on_conflict_do_nothing(index_elements=[PromptVariantRecord.id])
                )
                variant = self.session.get(PromptVariantRecord, task.variant.variant_id)
                if variant is None:
                    raise RuntimeError(
                        f"prompt variant could not be loaded: {task.variant.variant_id}"
                    )
                if (
                    variant.case_id != task.variant.case_id
                    or variant.strategy != task.variant.strategy
                    or variant.prompt != task.variant.prompt
                    or variant.seed != task.variant.seed
                    or variant.parameters != task.variant.parameters
                    or variant.meaning_preserving != task.variant.meaning_preserving
                ):
                    raise ValueError(
                        f"prompt variant identity collision: {task.variant.variant_id}"
                    )
        self.session.flush()
        for task in plan.tasks:
            generation = task.generation.model_dump(mode="json")
            generation_fingerprint = hashlib.sha256(
                json.dumps(generation, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            persistent_task_id = hashlib.sha256(
                json.dumps(
                    {
                        "experiment_id": experiment_id,
                        "planned_task_id": task.task_id,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            self.session.add(
                ExecutionTaskRecord(
                    id=persistent_task_id,
                    experiment_id=experiment_id,
                    ordinal=task.ordinal,
                    model_id=task.model_id,
                    model_fingerprint=task.model_fingerprint,
                    dataset_id=dataset.dataset_id,
                    dataset_version=dataset.version,
                    case_id=task.case_id,
                    variant_id=task.variant.variant_id,
                    generation_config=generation,
                    generation_fingerprint=generation_fingerprint,
                    repetition=task.repetition,
                    seed=task.seed,
                    evaluator=task.evaluator,
                    state="pending",
                    attempt_count=0,
                    max_attempts=specification.retry_policy.max_attempts,
                    next_attempt_at=now.timestamp(),
                    created_at=now,
                    updated_at=now,
                )
            )
        self._event(
            experiment_id,
            "experiment.validated",
            {
                "task_count": len(plan.tasks),
                "specification_fingerprint": plan.specification_fingerprint,
                "dataset_fingerprint": plan.dataset_fingerprint,
                "over_budget_approved": over_budget_approved,
            },
            now,
        )
        self.session.flush()
        return experiment_id

    def get(self, experiment_id: str) -> ExperimentRecord | None:
        return self.session.get(ExperimentRecord, experiment_id)

    def list_all(self) -> list[ExperimentRecord]:
        return list(
            self.session.scalars(
                select(ExperimentRecord)
                .where(ExperimentRecord.deleted_at.is_(None))
                .order_by(ExperimentRecord.created_at.desc())
            )
        )

    def tasks(self, experiment_id: str) -> list[ExecutionTaskRecord]:
        return list(
            self.session.scalars(
                select(ExecutionTaskRecord)
                .where(ExecutionTaskRecord.experiment_id == experiment_id)
                .order_by(ExecutionTaskRecord.ordinal)
            )
        )

    def queue(self, experiment_id: str) -> None:
        record = self._required(experiment_id)
        record.state = transition_experiment(
            ExperimentState(record.state),
            ExperimentState.QUEUED,
        ).value
        record.updated_at = datetime.now(UTC)
        self._event(experiment_id, "experiment.queued", {}, record.updated_at)

    def pause(self, experiment_id: str) -> None:
        record = self._locked_required(experiment_id)
        current = ExperimentState(record.state)
        target = (
            ExperimentState.PAUSED if current == ExperimentState.QUEUED else ExperimentState.PAUSING
        )
        record.state = transition_experiment(current, target).value
        record.pause_requested = True
        record.updated_at = datetime.now(UTC)
        self._event(experiment_id, "experiment.pause_requested", {}, record.updated_at)
        if target == ExperimentState.PAUSING:
            self.pause_if_idle(experiment_id)

    def require_compatible_methodology(self, record: ExperimentRecord) -> None:
        if (
            record.evaluator_version != EVALUATOR_VERSION
            or record.mutation_engine_version != MUTATION_ENGINE_VERSION
        ):
            raise MethodologyIncompatibleError(
                "experiment methodology is unknown or incompatible; execution refused"
            )
        versions = set(
            self.session.scalars(
                select(EvaluationResultRecord.evaluator_version)
                .join(ExecutionTaskRecord, ExecutionTaskRecord.id == EvaluationResultRecord.task_id)
                .where(ExecutionTaskRecord.experiment_id == record.id)
            )
        )
        if versions - {EVALUATOR_VERSION}:
            raise MethodologyIncompatibleError(
                "experiment contains unknown or mixed evaluation methodology"
            )

    def resume(self, experiment_id: str) -> None:
        record = self._locked_required(experiment_id)
        self.require_compatible_methodology(record)
        record.state = transition_experiment(
            ExperimentState(record.state),
            ExperimentState.QUEUED,
        ).value
        record.pause_requested = False
        record.updated_at = datetime.now(UTC)
        self._event(experiment_id, "experiment.resumed", {}, record.updated_at)

    def cancel(self, experiment_id: str) -> None:
        record = self._locked_required(experiment_id)
        current = ExperimentState(record.state)
        target = (
            ExperimentState.CANCELLED
            if current
            in {
                ExperimentState.CREATED,
                ExperimentState.VALIDATED,
                ExperimentState.QUEUED,
            }
            else ExperimentState.CANCELLING
        )
        record.state = transition_experiment(current, target).value
        record.cancellation_requested = True
        record.pause_requested = False
        record.updated_at = datetime.now(UTC)
        for task in self.tasks(experiment_id):
            if task.state in {"pending", "retryable_failure"}:
                task.state = "cancelled"
                task.updated_at = record.updated_at
                task.finished_at = record.updated_at
        self._event(experiment_id, "experiment.cancel_requested", {}, record.updated_at)
        self._refresh_terminal_state(record)

    def pause_if_idle(self, experiment_id: str) -> None:
        record = self._required(experiment_id)
        if record.state != ExperimentState.PAUSING.value:
            return
        active = self.session.scalar(
            select(ExecutionTaskRecord.id)
            .where(
                ExecutionTaskRecord.experiment_id == experiment_id,
                ExecutionTaskRecord.state.in_(["claimed", "running", "evaluating"]),
            )
            .limit(1)
        )
        if active is None:
            record.state = transition_experiment(
                ExperimentState.PAUSING,
                ExperimentState.PAUSED,
            ).value
            record.updated_at = datetime.now(UTC)
            self._event(experiment_id, "experiment.paused", {}, record.updated_at)

    def refresh_terminal_state(self, experiment_id: str) -> None:
        self._refresh_terminal_state(self._required(experiment_id))

    def _refresh_terminal_state(self, record: ExperimentRecord) -> None:
        task_states = list(
            self.session.scalars(
                select(ExecutionTaskRecord.state).where(
                    ExecutionTaskRecord.experiment_id == record.id
                )
            )
        )
        active_states = {
            "pending",
            "claimed",
            "running",
            "evaluating",
            "retryable_failure",
        }
        if any(state in active_states for state in task_states):
            return
        if record.state == ExperimentState.CANCELLING.value:
            record.state = transition_experiment(
                ExperimentState.CANCELLING,
                ExperimentState.CANCELLED,
            ).value
        elif record.state in {ExperimentState.RUNNING.value, ExperimentState.QUEUED.value}:
            failed = any(state in {"permanent_failure", "cancelled"} for state in task_states)
            target = ExperimentState.COMPLETED_WITH_ERRORS if failed else ExperimentState.COMPLETED
            record.state = transition_experiment(ExperimentState(record.state), target).value
        else:
            return
        now = datetime.now(UTC)
        record.updated_at = now
        record.completed_at = now
        self._event(record.id, f"experiment.{record.state}", {}, now)

    def _locked_required(self, experiment_id: str) -> ExperimentRecord:
        # Acquire SQLite's write lock before observing the state. Refresh even if
        # the caller's session has already cached an older copy of this row.
        self.session.execute(
            update(ExperimentRecord)
            .where(ExperimentRecord.id == experiment_id)
            .values(updated_at=ExperimentRecord.updated_at)
            .execution_options(synchronize_session=False)
        )
        record = self.session.get(ExperimentRecord, experiment_id, populate_existing=True)
        if record is None:
            raise ValueError(f"unknown experiment ID: {experiment_id}")
        return record

    def _required(self, experiment_id: str) -> ExperimentRecord:
        record = self.get(experiment_id)
        if record is None:
            raise ValueError(f"unknown experiment ID: {experiment_id}")
        return record

    def _event(
        self,
        experiment_id: str,
        event_type: str,
        payload: dict[str, Any],
        occurred_at: datetime,
    ) -> None:
        self.session.add(
            ExperimentEventRecord(
                experiment_id=experiment_id,
                event_type=event_type,
                payload=payload,
                occurred_at=occurred_at,
            )
        )
