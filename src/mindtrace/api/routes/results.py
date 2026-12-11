from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from starlette.background import BackgroundTask

from mindtrace.api.dependencies import get_database
from mindtrace.api.errors import APIError
from mindtrace.api.routes.experiments import list_tasks
from mindtrace.api.schemas import Page, TaskResponse
from mindtrace.experiments.reporting import (
    analysis_report,
    create_manifest,
    export_results,
)
from mindtrace.persistence.database import Database
from mindtrace.persistence.experiment_models import ExecutionTaskRecord, ExperimentRecord

router = APIRouter()
_MAX_EXPORT_TASKS = 10_000


def _require_experiment(database: Database, experiment_id: str) -> None:
    with database.session() as session:
        if session.get(ExperimentRecord, experiment_id) is None:
            raise APIError(404, "experiment_not_found", "The requested experiment was not found.")


@router.get("/{experiment_id}/results", response_model=Page[TaskResponse])
def experiment_results(
    experiment_id: str,
    database: Annotated[Database, Depends(get_database)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    outcome: str | None = None,
    model_id: str | None = None,
    strategy: str | None = None,
) -> Page[TaskResponse]:
    _require_experiment(database, experiment_id)
    return list_tasks(
        experiment_id,
        database,
        offset,
        limit,
        state=None,
        outcome=outcome,
        model_id=model_id,
        strategy=strategy,
    )


@router.get("/{experiment_id}/statistics")
def experiment_statistics(
    experiment_id: str,
    database: Annotated[Database, Depends(get_database)],
) -> dict[str, Any]:
    try:
        return analysis_report(database, experiment_id).to_dict()
    except ValueError as exc:
        raise APIError(404, "experiment_not_found", str(exc)) from exc


@router.get("/{experiment_id}/manifest")
def experiment_manifest(
    experiment_id: str,
    database: Annotated[Database, Depends(get_database)],
) -> dict[str, Any]:
    _require_experiment(database, experiment_id)
    try:
        return create_manifest(database, experiment_id)
    except ValueError as exc:
        raise APIError(409, "manifest_unavailable", str(exc)) from exc


@router.get("/{experiment_id}/export")
def download_export(
    experiment_id: str,
    database: Annotated[Database, Depends(get_database)],
    export_format: Annotated[
        Literal["json", "csv", "markdown"],
        Query(alias="format"),
    ] = "json",
) -> FileResponse:
    _require_experiment(database, experiment_id)
    with database.session() as session:
        task_count = (
            session.scalar(
                select(func.count())
                .select_from(ExecutionTaskRecord)
                .where(ExecutionTaskRecord.experiment_id == experiment_id)
            )
            or 0
        )
    if task_count > _MAX_EXPORT_TASKS:
        raise APIError(
            413,
            "export_too_large",
            f"Exports are limited to {_MAX_EXPORT_TASKS} task rows.",
        )
    descriptor, temporary_name = tempfile.mkstemp(
        prefix="mindtrace-export-",
        suffix=f".{export_format}",
    )
    os.close(descriptor)
    path = Path(temporary_name)
    try:
        export_results(
            database,
            experiment_id,
            path,
            format=export_format,
            overwrite=True,
        )
    except ValueError as exc:
        path.unlink(missing_ok=True)
        raise APIError(409, "export_unavailable", str(exc)) from exc
    except OSError:
        path.unlink(missing_ok=True)
        raise
    media_types = {
        "json": "application/json",
        "csv": "text/csv; charset=utf-8",
        "markdown": "text/markdown; charset=utf-8",
    }
    return FileResponse(
        path,
        filename=f"mindtrace-{experiment_id}.{export_format}",
        media_type=media_types[export_format],
        background=BackgroundTask(path.unlink, missing_ok=True),
    )
