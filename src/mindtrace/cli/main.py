from __future__ import annotations

import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any, cast

import typer
from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from rich.console import Console
from rich.table import Table

from mindtrace import __version__
from mindtrace.config.settings import get_settings
from mindtrace.inference.discovery import discover_models
from mindtrace.inference.llama import InferenceError, LlamaCppAdapter
from mindtrace.persistence.database import (
    Database,
    ExecutionTelemetry,
    InferenceRequest,
    InferenceResponse,
    RuntimeConfiguration,
)
from mindtrace.persistence.repositories import ModelRepository

app = typer.Typer(help="MindTrace local LLM experimentation platform")
models_app = typer.Typer(help="Discover and inspect local GGUF models")
runtime_app = typer.Typer(help="Inspect the local inference runtime")
database_app = typer.Typer(help="Manage the application database schema")
app.add_typer(models_app, name="models")
app.add_typer(runtime_app, name="runtime")
app.add_typer(database_app, name="db")
console = Console()


def _database() -> Database:
    settings = get_settings()
    return Database(settings.database_url)


@database_app.command("upgrade")
def database_upgrade() -> None:
    """Apply pending Alembic migrations to the configured database."""
    settings = get_settings()
    migration_directory = files("mindtrace").joinpath("migrations")
    if not migration_directory.is_dir():
        migration_directory = Path(__file__).resolve().parents[3] / "migrations"
    if not migration_directory.is_dir():
        raise typer.BadParameter("MindTrace Alembic migrations are not installed")
    config = AlembicConfig()
    config.set_main_option("script_location", str(migration_directory))
    config.set_main_option("sqlalchemy.url", settings.database_url.replace("%", "%%"))
    config.attributes["database_url"] = settings.database_url
    alembic_command.upgrade(config, "head")


def _serialize_model(record: Any) -> dict[str, Any]:
    return {
        "id": record.id,
        "path": record.path,
        "filename": record.filename,
        "file_size": record.file_size,
        "architecture": record.architecture,
        "quantization": record.quantization,
        "parameter_count": record.parameter_count,
        "context_length": record.context_length,
        "chat_template_available": record.chat_template_available,
        "compatibility": record.compatibility,
        "fingerprint": record.fingerprint,
        "is_multimodal_projector": record.is_multimodal_projector,
        "discovered_at": record.discovered_at.isoformat(),
    }


@app.command()
def doctor(
    machine_readable: bool = typer.Option(False, "--json", help="Emit JSON"),
) -> None:
    settings = get_settings()
    runtime = LlamaCppAdapter(settings.llama_server_url, settings.llama_server_binary)
    binary = runtime.resolve_binary()
    nvidia = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    report: dict[str, Any] = {
        "mindtrace_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "llama_server_binary": str(binary) if binary else None,
        "llama_server_url": settings.llama_server_url,
        "llama_runtime_version": runtime.runtime_version(),
        "database_url": settings.database_url,
        "model_dirs": [str(path) for path in settings.model_dirs],
        "nvidia_smi": nvidia.stdout.strip() if nvidia.returncode == 0 else None,
        "nvidia_smi_error": nvidia.stderr.strip() if nvidia.returncode != 0 else None,
    }
    if machine_readable:
        console.print_json(json.dumps(report))
        return
    table = Table(title="MindTrace Environment")
    table.add_column("Check")
    table.add_column("Value")
    for key, value in report.items():
        table.add_row(key, str(value) if value is not None else "unavailable")
    console.print(table)


@models_app.command("discover")
def models_discover(
    machine_readable: bool = typer.Option(False, "--json"),
) -> None:
    settings = get_settings()
    database = _database()
    models = discover_models(settings.model_dirs, Path("data/cache"))
    with database.session() as session:
        repository = ModelRepository(session)
        for model in models:
            if not model.is_multimodal_projector:
                repository.register(model)
        session.commit()
        records = repository.list()
    output = [_serialize_model(record) for record in records]
    if machine_readable:
        console.print_json(json.dumps(output))
        return
    table = Table(title="Discovered GGUF Models")
    table.add_column("ID")
    table.add_column("Filename")
    table.add_column("Size")
    table.add_column("Architecture")
    table.add_column("Quantization")
    for item in output:
        table.add_row(
            item["id"],
            item["filename"],
            f"{item['file_size'] / 1024 / 1024 / 1024:.2f} GiB",
            item["architecture"] or "unknown",
            item["quantization"] or "unknown",
        )
    console.print(table)


@models_app.command("list")
def models_list(machine_readable: bool = typer.Option(False, "--json")) -> None:
    database = _database()
    with database.session() as session:
        records = ModelRepository(session).list()
        output = [_serialize_model(record) for record in records]
    if machine_readable:
        console.print_json(json.dumps(output))
        return
    table = Table(title="Registered Models")
    table.add_column("ID")
    table.add_column("Filename")
    table.add_column("Architecture")
    table.add_column("Chat Template")
    for item in output:
        table.add_row(
            item["id"],
            item["filename"],
            item["architecture"] or "unknown",
            str(item["chat_template_available"]),
        )
    console.print(table)


@models_app.command("inspect")
def models_inspect(model_id: str, machine_readable: bool = typer.Option(False, "--json")) -> None:
    with _database().session() as session:
        record = ModelRepository(session).get(model_id)
        if record is None:
            raise typer.BadParameter(f"unknown model ID: {model_id}")
        output = _serialize_model(record)
    if machine_readable:
        console.print_json(json.dumps(output))
    else:
        table = Table(title=f"Model {model_id}")
        table.add_column("Field")
        table.add_column("Value")
        for key, value in output.items():
            table.add_row(key, str(value))
        console.print(table)


@models_app.command("validate")
def models_validate(model_id: str) -> None:
    settings = get_settings()
    with _database().session() as session:
        record = ModelRepository(session).get(model_id)
        if record is None:
            raise typer.BadParameter(f"unknown model ID: {model_id}")
        if record.is_multimodal_projector:
            raise typer.BadParameter("model is a multimodal projector, not a language model")
    adapter = LlamaCppAdapter(
        settings.llama_server_url,
        settings.llama_server_binary,
        settings.llama_server_port,
        settings.gpu_layers,
        settings.context_size,
        settings.inference_timeout_seconds,
    )
    try:
        adapter.start(Path(record.path))
    except InferenceError as exc:
        console.print(f"[red]Validation failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        adapter.stop()
    console.print(f"[green]Validated[/green] {record.filename}")


@app.command("infer")
def infer(
    model: str = typer.Option(..., "--model"),
    prompt: str = typer.Option(..., "--prompt"),
) -> None:
    settings = get_settings()
    database = _database()
    with database.session() as session:
        record = ModelRepository(session).get(model)
        if record is None:
            raise typer.BadParameter(f"unknown model ID: {model}")
        chat_template_available = bool(record.chat_template_available)
        model_path = Path(record.path)
        adapter = LlamaCppAdapter(
            settings.llama_server_url,
            settings.llama_server_binary,
            settings.llama_server_port,
            settings.gpu_layers,
            settings.context_size,
            settings.inference_timeout_seconds,
        )
        try:
            adapter.start(model_path)
            result = adapter.infer(
                prompt,
                chat_template_available=chat_template_available,
                max_tokens=settings.output_token_limit,
                temperature=0.0,
            )
            runtime_version = adapter.runtime_version()
        except InferenceError as exc:
            console.print(f"[red]Inference failed:[/red] {exc}")
            raise typer.Exit(code=1) from exc
        finally:
            adapter.stop()
        request = InferenceRequest(
            id=result.request_id,
            model_id=model,
            prompt=prompt,
            generation_config={
                "temperature": 0.0,
                "max_tokens": settings.output_token_limit,
            },
            created_at=datetime.now(UTC),
        )
        session.add(request)
        session.add(
            InferenceResponse(
                request_id=result.request_id,
                content=result.content,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                duration_seconds=result.duration_seconds,
                first_token_seconds=result.first_token_seconds,
                throughput=result.throughput,
                raw=result.raw,
                created_at=datetime.now(UTC),
            )
        )
        session.flush()
        session.add(
            ExecutionTelemetry(
                request_id=result.request_id,
                runtime_version=runtime_version,
                cpu_fallback=settings.gpu_layers <= 0,
                available_memory_bytes=None,
                error_class=None,
                error_message=None,
                created_at=datetime.now(UTC),
            )
        )
        session.add(
            RuntimeConfiguration(
                server_url=settings.llama_server_url,
                binary_path=str(adapter.resolve_binary())
                if adapter.resolve_binary() is not None
                else None,
                runtime_version=runtime_version,
                gpu_layers=settings.gpu_layers,
                context_size=settings.context_size,
                created_at=datetime.now(UTC),
            )
        )
        cast(Any, record).compatibility = (
            "verified-cpu" if settings.gpu_layers <= 0 else "verified-gpu"
        )
        session.commit()
    console.print(result.content)


@runtime_app.command("status")
def runtime_status(machine_readable: bool = typer.Option(False, "--json")) -> None:
    settings = get_settings()
    adapter = LlamaCppAdapter(
        settings.llama_server_url,
        settings.llama_server_binary,
        settings.llama_server_port,
        settings.gpu_layers,
        settings.context_size,
        settings.inference_timeout_seconds,
    )
    status = adapter.health()
    status["binary"] = str(adapter.resolve_binary()) if adapter.resolve_binary() else None
    status["server_url"] = settings.llama_server_url
    if machine_readable:
        console.print_json(json.dumps(status))
    else:
        table = Table(title="llama.cpp Runtime")
        table.add_column("Field")
        table.add_column("Value")
        for key, value in status.items():
            table.add_row(key, str(value))
        console.print(table)


@app.command("serve")
def serve() -> None:
    """Start the loopback FastAPI application server."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "mindtrace.api.main:app",
        host=settings.host,
        port=settings.port,
        log_level="info",
    )
