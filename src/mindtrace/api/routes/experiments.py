from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, Header, Query, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from mindtrace.api.dependencies import get_database, get_experiment_service
from mindtrace.api.errors import APIError
from mindtrace.api.schemas import (
    ExperimentCreateRequest,
    ExperimentPlanRequest,
    ExperimentResponse,
    ExperimentSubmissionResponse,
    LifecycleResponse,
    Page,
    TaskResponse,
)
from mindtrace.domain.experiments import StateTransitionError, TaskState
from mindtrace.experiments.datasets import DatasetSnapshot
from mindtrace.experiments.evaluation import EVALUATOR_VERSION
from mindtrace.experiments.mutations import MUTATION_ENGINE_VERSION
from mindtrace.experiments.reporting import create_manifest
from mindtrace.experiments.service import (
    ExperimentService,
    IdempotencyConflictError,
    PreparedExperiment,
)
from mindtrace.experiments.specification import ExperimentSpecification
from mindtrace.persistence.database import Database, InferenceResponse
from mindtrace.persistence.experiment_models import (
    DatasetVersion,
    EvaluationResultRecord,
    ExecutionTaskRecord,
    ExperimentEventRecord,
    ExperimentRecord,
    PromptVariantRecord,
)
from mindtrace.persistence.experiment_repositories import (
    ExperimentRepository,
    MethodologyIncompatibleError,
)

router = APIRouter()
_TERMINAL_TASK_STATES = {
    TaskState.SUCCEEDED.value,
    TaskState.PERMANENT_FAILURE.value,
    TaskState.CANCELLED.value,
}
logger = logging.getLogger(__name__)


def _plan_summary(prepared: PreparedExperiment, approved: bool) -> dict[str, Any]:
    specification = prepared.specification
    task_count = len(prepared.plan.tasks)
    over_budget = task_count > specification.max_inference_count or (
        specification.execution_time_budget_seconds is not None
        and prepared.plan.estimated_runtime_seconds is not None
        and prepared.plan.estimated_runtime_seconds > specification.execution_time_budget_seconds
    )
    return {
        "name": specification.name,
        "dataset_id": prepared.dataset.dataset_id,
        "dataset_version": prepared.dataset.version,
        "dataset_fingerprint": prepared.plan.dataset_fingerprint,
        "dataset_case_count": len(prepared.dataset.select(specification.case_ids)),
        "model_ids": list(prepared.models),
        "model_fingerprints": {
            model_id: model.fingerprint for model_id, model in prepared.models.items()
        },
        "planned_inference_count": task_count,
        "max_inference_count": specification.max_inference_count,
        "mutation_skips": [
            {"case_id": skipped.case_id, "strategy": skipped.strategy, "reason": skipped.reason}
            for skipped in prepared.plan.skipped_mutations
        ],
        "estimated_runtime_seconds": prepared.plan.estimated_runtime_seconds,
        "runtime_estimate_source": prepared.plan.runtime_estimate_source,
        "execution_time_budget_seconds": specification.execution_time_budget_seconds,
        "over_budget": over_budget,
        "over_budget_approved": over_budget and approved,
        "seed": specification.seed,
        "repetitions": specification.repetitions,
    }


def _experiment_response(session: Session, record: ExperimentRecord) -> ExperimentResponse:
    rows = session.execute(
        select(ExecutionTaskRecord.state, func.count())
        .where(ExecutionTaskRecord.experiment_id == record.id)
        .group_by(ExecutionTaskRecord.state)
    ).all()
    states = {state: count for state, count in rows}
    planned = sum(states.values())
    finished = sum(states.get(state, 0) for state in _TERMINAL_TASK_STATES)
    capacity = session.scalar(
        select(ExperimentEventRecord)
        .where(
            ExperimentEventRecord.experiment_id == record.id,
            ExperimentEventRecord.event_type == "worker.capacity",
        )
        .order_by(ExperimentEventRecord.id.desc())
        .limit(1)
    )
    return ExperimentResponse(
        experiment_id=record.id,
        name=record.name,
        state=record.state,
        planned_tasks=planned,
        task_states=states,
        progress=finished / planned if planned else 0.0,
        created_at=record.created_at.isoformat(),
        started_at=record.started_at.isoformat() if record.started_at else None,
        completed_at=record.completed_at.isoformat() if record.completed_at else None,
        deleted_at=record.deleted_at.isoformat() if record.deleted_at else None,
        parallel_limit=capacity.payload.get("slots") if capacity else None,
        scheduling_reason=capacity.payload.get("reason") if capacity else None,
    )


def _required_experiment(session: Session, experiment_id: str) -> ExperimentRecord:
    record = session.get(ExperimentRecord, experiment_id)
    if record is None:
        raise APIError(404, "experiment_not_found", "The requested experiment was not found.")
    return record


@router.post("/plan")
def plan_experiment(
    request: ExperimentPlanRequest,
    service: Annotated[ExperimentService, Depends(get_experiment_service)],
) -> dict[str, Any]:
    try:
        prepared = service.prepare(
            request.specification,
            allow_over_budget=request.approve_over_budget,
        )
    except (OSError, ValueError) as exc:
        logger.warning(
            "experiment_plan_rejected",
            extra={"error_class": type(exc).__name__},
        )
        raise APIError(
            422,
            "experiment_plan_invalid",
            "The specification, dataset, or model inputs could not be prepared.",
        ) from exc
    return _plan_summary(prepared, request.approve_over_budget)


@router.post("", response_model=ExperimentSubmissionResponse, status_code=201)
def create_experiment(
    request: ExperimentCreateRequest,
    response: Response,
    idempotency_key: Annotated[
        str,
        Header(alias="Idempotency-Key", min_length=1, max_length=128),
    ],
    database: Annotated[Database, Depends(get_database)],
    service: Annotated[ExperimentService, Depends(get_experiment_service)],
) -> ExperimentSubmissionResponse:
    try:
        existing = service.lookup_submission(
            idempotency_key,
            request.specification,
            over_budget_approved=request.approve_over_budget,
        )
        if existing is not None:
            experiment_id, state, prepared = existing
            response.status_code = 200
            return ExperimentSubmissionResponse(
                experiment_id=experiment_id,
                state=state,
                created=False,
                plan=_plan_summary(prepared, request.approve_over_budget),
            )
        prepared = service.prepare(
            request.specification,
            allow_over_budget=request.approve_over_budget,
        )
        plan = _plan_summary(prepared, request.approve_over_budget)
        experiment_id, created = service.submit(
            prepared,
            idempotency_key,
            over_budget_approved=bool(plan["over_budget"] and request.approve_over_budget),
        )
    except IdempotencyConflictError as exc:
        raise APIError(409, "idempotency_conflict", str(exc)) from exc
    except MethodologyIncompatibleError as exc:
        raise APIError(409, "methodology_incompatible", str(exc)) from exc
    except (OSError, ValueError) as exc:
        logger.warning(
            "experiment_submission_rejected",
            extra={"error_class": type(exc).__name__},
        )
        raise APIError(
            422,
            "experiment_submission_invalid",
            "The specification, dataset, or model inputs could not be prepared.",
        ) from exc
    if not created:
        response.status_code = 200
    with database.session() as session:
        state = _required_experiment(session, experiment_id).state
    return ExperimentSubmissionResponse(
        experiment_id=experiment_id,
        state=state,
        created=created,
        plan=plan,
    )


@router.get("", response_model=Page[ExperimentResponse])
def list_experiments(
    database: Annotated[Database, Depends(get_database)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    deleted: bool = False,
) -> Page[ExperimentResponse]:
    condition = (
        ExperimentRecord.deleted_at.is_not(None)
        if deleted
        else ExperimentRecord.deleted_at.is_(None)
    )
    with database.session() as session:
        total = (
            session.scalar(select(func.count()).select_from(ExperimentRecord).where(condition)) or 0
        )
        records = list(
            session.scalars(
                select(ExperimentRecord)
                .where(condition)
                .order_by(ExperimentRecord.created_at.desc(), ExperimentRecord.id)
                .offset(offset)
                .limit(limit)
            )
        )
        items = [_experiment_response(session, record) for record in records]
    return Page(items=items, total=int(total), offset=offset, limit=limit)


@router.get("/{experiment_id}", response_model=ExperimentResponse)
def get_experiment(
    experiment_id: str,
    database: Annotated[Database, Depends(get_database)],
) -> ExperimentResponse:
    with database.session() as session:
        record = _required_experiment(session, experiment_id)
        return _experiment_response(session, record)


@router.get("/{experiment_id}/tasks", response_model=Page[TaskResponse])
def list_tasks(
    experiment_id: str,
    database: Annotated[Database, Depends(get_database)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    state: str | None = None,
    outcome: str | None = None,
    model_id: str | None = None,
    strategy: str | None = None,
) -> Page[TaskResponse]:
    valid_states = {item.value for item in TaskState}
    valid_outcomes = {"correct", "incorrect", "ambiguous", "unparseable", "unsupported"}
    if state is not None and state not in valid_states:
        raise APIError(422, "invalid_task_filter", "The task state filter is not supported.")
    if outcome is not None and outcome not in valid_outcomes:
        raise APIError(422, "invalid_outcome_filter", "The evaluation outcome filter is invalid.")

    with database.session() as session:
        experiment = _required_experiment(session, experiment_id)
        query = select(ExecutionTaskRecord).where(
            ExecutionTaskRecord.experiment_id == experiment_id
        )
        if state is not None:
            query = query.where(ExecutionTaskRecord.state == state)
        if model_id is not None:
            query = query.where(ExecutionTaskRecord.model_id == model_id)
        if outcome is not None:
            query = query.join(
                EvaluationResultRecord,
                EvaluationResultRecord.task_id == ExecutionTaskRecord.id,
            ).where(EvaluationResultRecord.outcome == outcome)
        if strategy is not None:
            query = query.join(
                PromptVariantRecord,
                PromptVariantRecord.id == ExecutionTaskRecord.variant_id,
            ).where(PromptVariantRecord.strategy == strategy)
        total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
        tasks = list(
            session.scalars(query.order_by(ExecutionTaskRecord.ordinal).offset(offset).limit(limit))
        )
        dataset_record = session.get(
            DatasetVersion,
            (experiment.dataset_id, experiment.dataset_version),
        )
        if dataset_record is None:
            raise RuntimeError("experiment dataset snapshot is unavailable")
        dataset = DatasetSnapshot.model_validate(dataset_record.content, strict=False)
        cases = {case.case_id: case for case in dataset.cases}
        items: list[TaskResponse] = []
        for task in tasks:
            case = cases.get(task.case_id)
            variant = session.get(PromptVariantRecord, task.variant_id)
            if case is None or variant is None:
                raise RuntimeError(f"task {task.id} references unavailable prompt data")
            result = session.scalar(
                select(EvaluationResultRecord).where(EvaluationResultRecord.task_id == task.id)
            )
            response_record = (
                session.get(InferenceResponse, task.inference_response_id)
                if task.inference_response_id is not None
                else None
            )
            items.append(
                TaskResponse(
                    task_id=task.id,
                    ordinal=task.ordinal,
                    model_id=task.model_id,
                    case_id=task.case_id,
                    category=case.category,
                    strategy=variant.strategy,
                    repetition=task.repetition,
                    seed=task.seed,
                    state=task.state,
                    attempt_count=task.attempt_count,
                    max_attempts=task.max_attempts,
                    outcome=result.outcome if result is not None else None,
                    error_class=task.error_class,
                    error_message=task.error_message,
                    original_prompt=case.baseline_prompt,
                    executed_prompt=variant.prompt,
                    expected_answer=case.expected_answer,
                    accepted_answers=case.accepted_answers,
                    response=(
                        cast(str, response_record.content) if response_record is not None else None
                    ),
                    extracted_answer=result.extracted_answer if result is not None else None,
                    evidence=result.evidence if result is not None else [],
                    details=result.details if result is not None else {},
                    generation_config=task.generation_config,
                    duration_seconds=(
                        cast(float | None, response_record.duration_seconds)
                        if response_record is not None
                        else None
                    ),
                    throughput_tokens_per_second=(
                        cast(float | None, response_record.throughput)
                        if response_record is not None
                        else None
                    ),
                )
            )
    return Page(items=items, total=int(total), offset=offset, limit=limit)


@router.get("/{experiment_id}/events")
def list_events(
    experiment_id: str,
    database: Annotated[Database, Depends(get_database)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> Page[dict[str, Any]]:
    with database.session() as session:
        _required_experiment(session, experiment_id)
        total = (
            session.scalar(
                select(func.count())
                .select_from(ExperimentEventRecord)
                .where(ExperimentEventRecord.experiment_id == experiment_id)
            )
            or 0
        )
        events = list(
            session.scalars(
                select(ExperimentEventRecord)
                .where(ExperimentEventRecord.experiment_id == experiment_id)
                .order_by(ExperimentEventRecord.occurred_at.desc(), ExperimentEventRecord.id.desc())
                .offset(offset)
                .limit(limit)
            )
        )
        items = [
            {
                "id": event.id,
                "event_type": event.event_type,
                "payload": event.payload,
                "occurred_at": event.occurred_at.isoformat(),
            }
            for event in events
        ]
    return Page(items=items, total=int(total), offset=offset, limit=limit)


def _transition(
    experiment_id: str,
    action: str,
    database: Database,
) -> LifecycleResponse:
    try:
        with database.session() as session:
            repository = ExperimentRepository(session)
            if action == "pause":
                repository.pause(experiment_id)
            elif action == "resume":
                repository.resume(experiment_id)
            else:
                repository.cancel(experiment_id)
            record = _required_experiment(session, experiment_id)
            session.commit()
            return LifecycleResponse(
                experiment_id=experiment_id,
                action=action,
                state=record.state,
                note=(
                    "Cancellation is cooperative; an active inference request may finish first."
                    if action == "cancel" and record.state == "cancelling"
                    else None
                ),
            )
    except MethodologyIncompatibleError as exc:
        raise APIError(409, "methodology_incompatible", str(exc)) from exc
    except StateTransitionError as exc:
        raise APIError(409, "invalid_lifecycle_transition", str(exc)) from exc
    except ValueError as exc:
        raise APIError(404, "experiment_not_found", str(exc)) from exc


@router.post("/{experiment_id}/pause", response_model=LifecycleResponse)
def pause_experiment(
    experiment_id: str,
    database: Annotated[Database, Depends(get_database)],
) -> LifecycleResponse:
    return _transition(experiment_id, "pause", database)


@router.post("/{experiment_id}/resume", response_model=LifecycleResponse)
def resume_experiment(
    experiment_id: str,
    database: Annotated[Database, Depends(get_database)],
) -> LifecycleResponse:
    return _transition(experiment_id, "resume", database)


@router.post("/{experiment_id}/cancel", response_model=LifecycleResponse)
def cancel_experiment(
    experiment_id: str,
    database: Annotated[Database, Depends(get_database)],
) -> LifecycleResponse:
    return _transition(experiment_id, "cancel", database)


@router.post(
    "/{experiment_id}/replay",
    response_model=ExperimentSubmissionResponse,
    status_code=201,
)
def replay_experiment(
    experiment_id: str,
    response: Response,
    idempotency_key: Annotated[
        str,
        Header(alias="Idempotency-Key", min_length=1, max_length=128),
    ],
    database: Annotated[Database, Depends(get_database)],
    service: Annotated[ExperimentService, Depends(get_experiment_service)],
) -> ExperimentSubmissionResponse:
    try:
        manifest = create_manifest(database, experiment_id)
        with database.session() as session:
            original = _required_experiment(session, experiment_id)
            specification = ExperimentSpecification.model_validate(
                original.specification,
                strict=True,
            )
            expected_models = dict(original.model_snapshots)
            expected_dataset = original.dataset_fingerprint
            approved = original.over_budget_approved
            versions = set(
                session.scalars(
                    select(EvaluationResultRecord.evaluator_version)
                    .join(
                        ExecutionTaskRecord,
                        ExecutionTaskRecord.id == EvaluationResultRecord.task_id,
                    )
                    .where(ExecutionTaskRecord.experiment_id == experiment_id)
                )
            )
            if (
                original.evaluator_version != EVALUATOR_VERSION
                or original.mutation_engine_version != MUTATION_ENGINE_VERSION
                or versions - {EVALUATOR_VERSION}
            ):
                raise APIError(
                    409,
                    "replay_methodology_incompatible",
                    "Recorded methodology is unknown, mixed, or incompatible.",
                )
        prepared = service.prepare(specification, allow_over_budget=approved)
        actual_models = {model_id: model.fingerprint for model_id, model in prepared.models.items()}
        if (
            manifest["dataset"]["fingerprint"] != prepared.plan.dataset_fingerprint
            or expected_dataset != prepared.plan.dataset_fingerprint
            or expected_models != actual_models
        ):
            raise APIError(
                409,
                "replay_inputs_changed",
                "The saved dataset or model fingerprints no longer match current inputs.",
            )
        plan = _plan_summary(prepared, approved)
        new_id, created = service.submit(
            prepared,
            idempotency_key,
            over_budget_approved=approved,
        )
    except APIError:
        raise
    except IdempotencyConflictError as exc:
        raise APIError(409, "idempotency_conflict", str(exc)) from exc
    except (OSError, ValueError) as exc:
        logger.warning(
            "experiment_replay_rejected",
            extra={"experiment_id": experiment_id, "error_class": type(exc).__name__},
        )
        raise APIError(
            409,
            "replay_not_possible",
            "The saved experiment could not be reproduced with current inputs.",
        ) from exc
    if not created:
        response.status_code = 200
    with database.session() as session:
        state = _required_experiment(session, new_id).state
    return ExperimentSubmissionResponse(
        experiment_id=new_id,
        state=state,
        created=created,
        plan=plan,
    )


@router.delete("/{experiment_id}", response_model=ExperimentResponse)
def delete_experiment(
    experiment_id: str,
    database: Annotated[Database, Depends(get_database)],
) -> ExperimentResponse:
    with database.session() as session:
        record = _required_experiment(session, experiment_id)
        if record.state not in {"completed", "completed_with_errors", "cancelled", "failed"}:
            raise APIError(
                409, "run_still_active", "Cancel the run and wait for it to finish first."
            )
        active = session.scalar(
            select(func.count())
            .select_from(ExecutionTaskRecord)
            .where(
                ExecutionTaskRecord.experiment_id == experiment_id,
                ExecutionTaskRecord.state.in_(["claimed", "running", "evaluating"]),
            )
        )
        if active:
            raise APIError(409, "run_still_active", "Wait for active tasks to finish first.")
        record.deleted_at = record.deleted_at or datetime.now(UTC)
        session.commit()
        session.refresh(record)
        return _experiment_response(session, record)


@router.post("/{experiment_id}/restore", response_model=ExperimentResponse)
def restore_experiment(
    experiment_id: str,
    database: Annotated[Database, Depends(get_database)],
) -> ExperimentResponse:
    with database.session() as session:
        record = _required_experiment(session, experiment_id)
        record.deleted_at = None
        session.commit()
        return _experiment_response(session, record)
