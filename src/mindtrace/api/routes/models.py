from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Annotated, cast

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select

from mindtrace.api.dependencies import get_database
from mindtrace.api.errors import APIError
from mindtrace.api.schemas import (
    ModelDiscoveryRequest,
    ModelResponse,
    ModelValidationResponse,
    Page,
)
from mindtrace.config.settings import Settings, get_settings
from mindtrace.inference.discovery import discover_models
from mindtrace.inference.llama import InferenceError, LlamaCppAdapter
from mindtrace.persistence.database import Database, ModelRecord
from mindtrace.persistence.experiment_models import WorkerLeaseRecord
from mindtrace.persistence.repositories import ModelRepository

router = APIRouter()
logger = logging.getLogger(__name__)


def _model_response(record: ModelRecord) -> ModelResponse:
    return ModelResponse(
        id=cast(str, record.id),
        filename=cast(str, record.filename),
        file_size=cast(int, record.file_size),
        architecture=cast(str | None, record.architecture),
        quantization=cast(str | None, record.quantization),
        parameter_count=cast(str | None, record.parameter_count),
        context_length=cast(int | None, record.context_length),
        chat_template_available=cast(bool, record.chat_template_available),
        compatibility=cast(str, record.compatibility),
        fingerprint=cast(str, record.fingerprint),
        discovered_at=cast(datetime, record.discovered_at).isoformat(),
    )


@router.get("", response_model=Page[ModelResponse])
def list_models(
    database: Annotated[Database, Depends(get_database)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> Page[ModelResponse]:
    with database.session() as session:
        total = session.scalar(select(func.count()).select_from(ModelRecord)) or 0
        records = list(
            session.scalars(
                select(ModelRecord)
                .order_by(ModelRecord.filename, ModelRecord.id)
                .offset(offset)
                .limit(limit)
            )
        )
        items = [_model_response(record) for record in records]
    return Page(items=items, total=int(total), offset=offset, limit=limit)


@router.post("/discover", response_model=Page[ModelResponse])
def discover(
    database: Annotated[Database, Depends(get_database)],
    settings: Annotated[Settings, Depends(get_settings)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    request: ModelDiscoveryRequest | None = None,
) -> Page[ModelResponse]:
    roots = settings.model_dirs
    if request is not None:
        roots = []
        for value in request.directories:
            if len(value) > 4096:
                raise APIError(422, "invalid_model_folder", "The folder path is too long.")
            path = Path(value).expanduser()
            if not path.is_absolute() or not path.is_dir():
                raise APIError(
                    422, "invalid_model_folder", "Choose an existing absolute folder path."
                )
            roots.append(path.resolve())
    discovered = discover_models(roots, Path("data/cache"))
    with database.session() as session:
        repository = ModelRepository(session)
        for model in discovered:
            if not model.is_multimodal_projector:
                repository.register(model)
        session.commit()
        total = session.scalar(select(func.count()).select_from(ModelRecord)) or 0
        records = list(
            session.scalars(
                select(ModelRecord)
                .order_by(ModelRecord.filename, ModelRecord.id)
                .offset(offset)
                .limit(limit)
            )
        )
        items = [_model_response(record) for record in records]
    return Page(items=items, total=int(total), offset=offset, limit=limit)


@router.get("/directories")
def model_directories(settings: Annotated[Settings, Depends(get_settings)]) -> dict[str, list[str]]:
    return {"directories": [str(path.expanduser().resolve()) for path in settings.model_dirs]}


@router.get("/{model_id}", response_model=ModelResponse)
def inspect_model(
    model_id: str,
    database: Annotated[Database, Depends(get_database)],
) -> ModelResponse:
    with database.session() as session:
        record = ModelRepository(session).get(model_id)
        if record is None:
            raise APIError(404, "model_not_found", "The requested model is not registered.")
        if cast(bool, record.is_multimodal_projector):
            raise APIError(404, "model_not_found", "The requested model is not registered.")
        return _model_response(record)


@router.post("/{model_id}/validate", response_model=ModelValidationResponse)
def validate_model(
    model_id: str,
    database: Annotated[Database, Depends(get_database)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ModelValidationResponse:
    with database.session() as session:
        lease = session.get(WorkerLeaseRecord, 1)
        if lease and lease.owner_id and lease.expires_at and lease.expires_at > time.time():
            raise APIError(409, "runtime_busy", "Wait for the worker before checking a model.")
        record = ModelRepository(session).get(model_id)
        if record is None or cast(bool, record.is_multimodal_projector):
            raise APIError(404, "model_not_found", "The requested model is not registered.")
        model_path = cast(str, record.path)
    adapter = LlamaCppAdapter(
        settings.llama_server_url,
        settings.llama_server_binary,
        settings.llama_server_port,
        settings.gpu_layers,
        settings.context_size,
        settings.inference_timeout_seconds,
    )
    try:
        adapter.start(Path(model_path))
        runtime_version = adapter.runtime_version()
    except (InferenceError, OSError) as exc:
        logger.warning(
            "model_validation_failed",
            extra={"model_id": model_id, "error_class": type(exc).__name__},
        )
        raise APIError(
            422,
            "model_validation_failed",
            "The configured runtime could not verify this model.",
        ) from exc
    finally:
        adapter.stop()
    return ModelValidationResponse(
        model_id=model_id,
        runtime_identity_verified=True,
        runtime_version=runtime_version,
        gpu_layers=settings.gpu_layers,
        context_size=settings.context_size,
    )
