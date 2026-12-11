from __future__ import annotations

import platform
import subprocess
import time
from datetime import UTC
from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy import text

from mindtrace import __version__
from mindtrace.api.dependencies import get_database
from mindtrace.api.schemas import HealthResponse, SystemStatusResponse
from mindtrace.config.settings import Settings, get_settings
from mindtrace.inference.llama import LlamaCppAdapter
from mindtrace.persistence.database import Database
from mindtrace.persistence.experiment_models import WorkerLeaseRecord

router = APIRouter()
system_router = APIRouter()


def _runtime(settings: Settings) -> tuple[bool, str | None]:
    adapter = LlamaCppAdapter(
        settings.llama_server_url,
        settings.llama_server_binary,
        settings.llama_server_port,
        settings.gpu_layers,
        settings.context_size,
        settings.inference_timeout_seconds,
    )
    available = adapter.health().get("status") in {"ok", "healthy"}
    return available, adapter.runtime_version() if available else None


def _hardware() -> tuple[str | None, str | None, str | None, str | None]:
    cpu = platform.processor() or None
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return cpu, None, None, None
    if result.returncode != 0:
        return cpu, None, None, None
    output_lines = result.stdout.splitlines()
    if not output_lines:
        return cpu, None, None, None
    values = [value.strip() for value in output_lines[0].split(",")]
    if len(values) != 3:
        return cpu, None, None, None
    return cpu, values[0], values[1], values[2]


@router.get("/health", response_model=HealthResponse)
@router.get("/health/live", response_model=HealthResponse)
def health_live() -> HealthResponse:
    return HealthResponse(application="alive", runtime_available=None)


@router.get("/health/ready", response_model=HealthResponse)
def health_ready(
    settings: Annotated[Settings, Depends(get_settings)],
    database: Annotated[Database, Depends(get_database)],
) -> HealthResponse:
    with database.session() as session:
        session.execute(text("SELECT 1"))
    runtime_available, _runtime_version = _runtime(settings)
    return HealthResponse(application="ready", runtime_available=runtime_available)


@system_router.get("/system", response_model=SystemStatusResponse)
def system_status(
    settings: Annotated[Settings, Depends(get_settings)],
    database: Annotated[Database, Depends(get_database)],
) -> SystemStatusResponse:
    with database.session() as session:
        revision: str = str(
            session.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
        )
        lease = session.get(WorkerLeaseRecord, 1)
        worker_active = bool(
            lease is not None
            and lease.owner_id is not None
            and lease.expires_at is not None
            and lease.expires_at > time.time()
        )
        heartbeat = lease.heartbeat_at if lease is not None else None
    runtime_available, runtime_version = _runtime(settings)
    cpu, gpu, gpu_memory, gpu_driver = _hardware()
    return SystemStatusResponse(
        version=__version__,
        database="available",
        migration_revision=str(revision),
        runtime_available=runtime_available,
        runtime_version=runtime_version,
        worker_active=worker_active,
        worker_heartbeat_at=(
            heartbeat.replace(tzinfo=UTC).isoformat()
            if heartbeat is not None and heartbeat.tzinfo is None
            else heartbeat.isoformat()
            if heartbeat is not None
            else None
        ),
        cpu=cpu,
        gpu=gpu,
        gpu_memory=gpu_memory,
        gpu_driver=gpu_driver,
    )
