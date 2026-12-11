from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class ExperimentState(StrEnum):
    CREATED = "created"
    VALIDATED = "validated"
    QUEUED = "queued"
    RUNNING = "running"
    PAUSING = "pausing"
    PAUSED = "paused"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
    COMPLETED = "completed"
    COMPLETED_WITH_ERRORS = "completed_with_errors"
    FAILED = "failed"


class TaskState(StrEnum):
    PENDING = "pending"
    CLAIMED = "claimed"
    RUNNING = "running"
    EVALUATING = "evaluating"
    SUCCEEDED = "succeeded"
    RETRYABLE_FAILURE = "retryable_failure"
    PERMANENT_FAILURE = "permanent_failure"
    CANCELLED = "cancelled"


EXPERIMENT_TRANSITIONS: dict[ExperimentState, frozenset[ExperimentState]] = {
    ExperimentState.CREATED: frozenset(
        {ExperimentState.VALIDATED, ExperimentState.CANCELLED, ExperimentState.FAILED}
    ),
    ExperimentState.VALIDATED: frozenset(
        {ExperimentState.QUEUED, ExperimentState.CANCELLED, ExperimentState.FAILED}
    ),
    ExperimentState.QUEUED: frozenset(
        {
            ExperimentState.RUNNING,
            ExperimentState.PAUSED,
            ExperimentState.CANCELLED,
            ExperimentState.COMPLETED,
            ExperimentState.COMPLETED_WITH_ERRORS,
        }
    ),
    ExperimentState.RUNNING: frozenset(
        {
            ExperimentState.PAUSING,
            ExperimentState.CANCELLING,
            ExperimentState.COMPLETED,
            ExperimentState.COMPLETED_WITH_ERRORS,
            ExperimentState.FAILED,
        }
    ),
    ExperimentState.PAUSING: frozenset({ExperimentState.PAUSED, ExperimentState.CANCELLING}),
    ExperimentState.PAUSED: frozenset({ExperimentState.QUEUED, ExperimentState.CANCELLING}),
    ExperimentState.CANCELLING: frozenset(
        {ExperimentState.CANCELLED, ExperimentState.COMPLETED_WITH_ERRORS}
    ),
    ExperimentState.CANCELLED: frozenset(),
    ExperimentState.COMPLETED: frozenset(),
    ExperimentState.COMPLETED_WITH_ERRORS: frozenset(),
    ExperimentState.FAILED: frozenset(),
}

TASK_TRANSITIONS: dict[TaskState, frozenset[TaskState]] = {
    TaskState.PENDING: frozenset(
        {TaskState.CLAIMED, TaskState.PERMANENT_FAILURE, TaskState.CANCELLED}
    ),
    TaskState.CLAIMED: frozenset(
        {
            TaskState.RUNNING,
            TaskState.EVALUATING,
            TaskState.RETRYABLE_FAILURE,
            TaskState.PERMANENT_FAILURE,
            TaskState.CANCELLED,
        }
    ),
    TaskState.RUNNING: frozenset(
        {
            TaskState.EVALUATING,
            TaskState.RETRYABLE_FAILURE,
            TaskState.PERMANENT_FAILURE,
            TaskState.CANCELLED,
        }
    ),
    TaskState.EVALUATING: frozenset(
        {
            TaskState.SUCCEEDED,
            TaskState.RETRYABLE_FAILURE,
            TaskState.PERMANENT_FAILURE,
            TaskState.CANCELLED,
        }
    ),
    TaskState.SUCCEEDED: frozenset(),
    TaskState.RETRYABLE_FAILURE: frozenset(
        {TaskState.CLAIMED, TaskState.PERMANENT_FAILURE, TaskState.CANCELLED}
    ),
    TaskState.PERMANENT_FAILURE: frozenset(),
    TaskState.CANCELLED: frozenset(),
}


@dataclass(frozen=True)
class StateTransitionError(ValueError):
    entity: str
    current: str
    requested: str

    def __str__(self) -> str:
        return f"invalid {self.entity} state transition: {self.current} -> {self.requested}"


def transition_experiment(current: ExperimentState, target: ExperimentState) -> ExperimentState:
    if target not in EXPERIMENT_TRANSITIONS[current]:
        raise StateTransitionError("experiment", current.value, target.value)
    return target


def transition_task(current: TaskState, target: TaskState) -> TaskState:
    if target not in TASK_TRANSITIONS[current]:
        raise StateTransitionError("task", current.value, target.value)
    return target


def canonical_value(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=False)
    if isinstance(value, dict):
        return {key: canonical_value(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [canonical_value(item) for item in value]
    return value
