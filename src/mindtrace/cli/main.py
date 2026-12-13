from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any, cast

import typer
from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from rich.console import Console
from rich.table import Table
from sqlalchemy import select

from mindtrace import __version__
from mindtrace.config.settings import get_settings
from mindtrace.experiments.datasets import load_jsonl, load_seed_dataset
from mindtrace.experiments.reporting import (
    analysis_report,
    create_manifest,
    experiment_summary,
    export_results,
)
from mindtrace.experiments.service import ExperimentService
from mindtrace.experiments.specification import ExperimentSpecification, load_specification
from mindtrace.experiments.worker import ExperimentWorker
from mindtrace.inference.discovery import discover_models
from mindtrace.inference.llama import InferenceError, LlamaCppAdapter
from mindtrace.persistence.database import (
    Database,
    ExecutionTelemetry,
    InferenceRequest,
    InferenceResponse,
    RuntimeConfiguration,
)
from mindtrace.persistence.experiment_models import DatasetVersion, ExperimentRecord
from mindtrace.persistence.experiment_repositories import (
    ExperimentRepository,
    MethodologyIncompatibleError,
)
from mindtrace.persistence.repositories import ModelRepository

app = typer.Typer(help="MindTrace local LLM experimentation platform")
models_app = typer.Typer(help="Discover and inspect local GGUF models")
runtime_app = typer.Typer(help="Inspect the local inference runtime")
database_app = typer.Typer(help="Manage the application database schema")
datasets_app = typer.Typer(help="Import and inspect versioned benchmark datasets")
experiments_app = typer.Typer(help="Plan and execute reproducible experiments")
worker_app = typer.Typer(help="Run the durable experiment worker")
app.add_typer(models_app, name="models")
app.add_typer(runtime_app, name="runtime")
app.add_typer(database_app, name="db")
app.add_typer(datasets_app, name="datasets")
app.add_typer(experiments_app, name="experiment")
app.add_typer(worker_app, name="worker")
console = Console()


def _database() -> Database:
    settings = get_settings()
    return Database(settings.database_url)


def _experiment_service(database: Database) -> ExperimentService:
    return ExperimentService(database, fingerprint_cache_dir=Path("data/cache"))


def _load_prepared_experiment(
    specification_path: Path,
    *,
    approve_over_budget: bool,
) -> tuple[ExperimentService, ExperimentSpecification, Any]:
    try:
        specification = load_specification(specification_path)
        service = _experiment_service(_database())
        prepared = service.prepare(
            specification,
            allow_over_budget=approve_over_budget,
        )
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    return service, specification, prepared


def _plan_summary(prepared: Any, approved: bool) -> dict[str, Any]:
    specification = prepared.specification
    over_budget = len(prepared.plan.tasks) > specification.max_inference_count or (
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
        "planned_inference_count": len(prepared.plan.tasks),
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


def _emit_json(value: Any) -> None:
    console.print_json(json.dumps(value, ensure_ascii=False))


def _render_experiment_summary(summary: dict[str, object]) -> None:
    table = Table(title=f"Experiment {summary['experiment_id']}")
    table.add_column("Measure")
    table.add_column("Value")
    for key in (
        "name",
        "state",
        "planned_tasks",
        "task_states",
        "root_seed",
        "estimated_runtime_seconds",
        "runtime_estimate_source",
        "measured_wall_seconds",
        "mean_inference_duration_seconds",
    ):
        table.add_row(key, str(summary.get(key)))
    console.print(table)


def _render_analysis(report: dict[str, Any]) -> None:
    groups = cast(dict[str, dict[str, Any]], report["groups"])
    comparisons = cast(list[dict[str, Any]], report["paired_comparisons"])
    model_comparisons = cast(list[dict[str, Any]], report["model_comparisons"])
    table = Table(title="Model / Category / Strategy Statistics")
    table.add_column("Group")
    table.add_column("Meaning-preserving")
    table.add_column("Accuracy")
    table.add_column("95% case-cluster CI")
    table.add_column("Coverage")
    table.add_column("Errors")
    for group, values in groups.items():
        table.add_row(
            group,
            str(values["meaning_preserving"]),
            str(values["accuracy"]),
            f"{values['accuracy_ci_lower']} .. {values['accuracy_ci_upper']}",
            str(values["coverage"]),
            str(values["errors"]),
        )
    console.print(table)
    console.print_json(
        json.dumps(
            {
                "paired_comparisons": comparisons,
                "model_comparisons": model_comparisons,
            }
        )
    )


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


@worker_app.command("start")
def worker_start(
    poll_interval_seconds: float = typer.Option(1.0, min=0.1, max=60.0),
) -> None:
    """Continuously claim queued experiment tasks until interrupted."""
    database = _database()
    settings = get_settings()
    worker = ExperimentWorker(database, settings)
    runnable_states = sorted(ExperimentWorker.RUNNABLE_EXPERIMENT_STATES)
    console.print("Starting the durable experiment worker; press Ctrl-C to stop.")
    reported_incompatible: set[str] = set()
    try:
        while True:
            with database.session() as session:
                experiment_ids = list(
                    session.scalars(
                        select(ExperimentRecord.id)
                        .where(ExperimentRecord.state.in_(runnable_states))
                        .order_by(ExperimentRecord.created_at, ExperimentRecord.id)
                    )
                )
            processed = 0
            for experiment_id in experiment_ids:
                try:
                    processed += worker.run(experiment_id, wait=False)
                    reported_incompatible.discard(experiment_id)
                except MethodologyIncompatibleError as exc:
                    if experiment_id not in reported_incompatible:
                        console.print(f"Experiment {experiment_id} cannot run: {exc}")
                        reported_incompatible.add(experiment_id)
            if processed == 0:
                time.sleep(poll_interval_seconds)
    except KeyboardInterrupt:
        console.print("Worker stopped.")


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
    try:
        nvidia = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        nvidia_output = nvidia.stdout.strip() if nvidia.returncode == 0 else None
        nvidia_error = nvidia.stderr.strip() if nvidia.returncode != 0 else None
    except (OSError, subprocess.SubprocessError) as exc:
        nvidia_output = None
        nvidia_error = str(exc)
    report: dict[str, Any] = {
        "mindtrace_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "llama_server_binary": str(binary) if binary else None,
        "llama_server_url": settings.llama_server_url,
        "llama_runtime_version": runtime.runtime_version(),
        "database_url": settings.database_url,
        "model_dirs": [str(path) for path in settings.model_dirs],
        "nvidia_smi": nvidia_output,
        "nvidia_smi_error": nvidia_error,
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
                cpu_fallback=None,
                available_memory_bytes=None,
                error_class=None,
                error_message=None,
                created_at=datetime.now(UTC),
            )
        )
        session.add(
            RuntimeConfiguration(
                request_id=result.request_id,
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
        # A successful request verifies model compatibility, not actual device offload.
        cast(Any, record).compatibility = "verified"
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


@datasets_app.command("validate")
def datasets_validate(
    source: Path,
    dataset_id: str = typer.Option(..., "--id"),
    version: str = typer.Option(..., "--version"),
) -> None:
    try:
        dataset = load_jsonl(source, dataset_id, version)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    category_counts: dict[str, int] = {}
    for case in dataset.cases:
        category_counts[case.category] = category_counts.get(case.category, 0) + 1
    _emit_json(
        {
            "dataset_id": dataset.dataset_id,
            "version": dataset.version,
            "fingerprint": dataset.fingerprint(),
            "case_count": len(dataset.cases),
            "category_counts": category_counts,
        }
    )


@datasets_app.command("import")
def datasets_import(
    source: Path,
    dataset_id: str = typer.Option(..., "--id"),
    version: str = typer.Option(..., "--version"),
) -> None:
    try:
        dataset = _experiment_service(_database()).import_dataset(source, dataset_id, version)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _emit_json(
        {
            "dataset_id": dataset.dataset_id,
            "version": dataset.version,
            "fingerprint": dataset.fingerprint(),
            "case_count": len(dataset.cases),
        }
    )


@datasets_app.command("list")
def datasets_list(machine_readable: bool = typer.Option(False, "--json")) -> None:
    datasets: dict[tuple[str, str], dict[str, Any]] = {}
    with _database().session() as session:
        for record in session.scalars(
            select(DatasetVersion).order_by(DatasetVersion.dataset_id, DatasetVersion.version)
        ):
            datasets[(record.dataset_id, record.version)] = {
                "dataset_id": record.dataset_id,
                "version": record.version,
                "fingerprint": record.fingerprint,
                "case_count": record.case_count,
                "source": "imported",
            }
    if ("core", "1.0.0") not in datasets:
        seed = load_seed_dataset()
        datasets[(seed.dataset_id, seed.version)] = {
            "dataset_id": seed.dataset_id,
            "version": seed.version,
            "fingerprint": seed.fingerprint(),
            "case_count": len(seed.cases),
            "source": "bundled",
        }
    values = list(datasets.values())
    if machine_readable:
        _emit_json(values)
        return
    table = Table(title="Versioned Datasets")
    table.add_column("Dataset")
    table.add_column("Version")
    table.add_column("Cases")
    table.add_column("Source")
    table.add_column("Fingerprint")
    for item in values:
        table.add_row(
            str(item["dataset_id"]),
            str(item["version"]),
            str(item["case_count"]),
            str(item["source"]),
            str(item["fingerprint"]),
        )
    console.print(table)


@datasets_app.command("inspect")
def datasets_inspect(
    dataset_id: str,
    version: str,
    machine_readable: bool = typer.Option(False, "--json"),
) -> None:
    try:
        dataset = _experiment_service(_database()).load_dataset(dataset_id, version)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    summary = {
        "dataset_id": dataset.dataset_id,
        "version": dataset.version,
        "fingerprint": dataset.fingerprint(),
        "case_count": len(dataset.cases),
        "categories": sorted({case.category for case in dataset.cases}),
    }
    if machine_readable:
        _emit_json(summary)
    else:
        table = Table(title=f"Dataset {dataset_id}@{version}")
        table.add_column("Field")
        table.add_column("Value")
        for key, value in summary.items():
            table.add_row(key, str(value))
        console.print(table)


@experiments_app.command("plan")
def experiment_plan(
    specification_path: Path,
    approve_over_budget: bool = typer.Option(
        False,
        "--approve-over-budget",
        help="Explicitly allow plans above a configured workload or runtime budget",
    ),
    machine_readable: bool = typer.Option(False, "--json"),
) -> None:
    _service, _specification, prepared = _load_prepared_experiment(
        specification_path,
        approve_over_budget=approve_over_budget,
    )
    result = _plan_summary(prepared, approve_over_budget)
    if machine_readable:
        _emit_json(result)
    else:
        table = Table(title="Experiment Plan")
        table.add_column("Measure")
        table.add_column("Value")
        for key in (
            "name",
            "dataset_id",
            "dataset_version",
            "dataset_case_count",
            "model_ids",
            "planned_inference_count",
            "max_inference_count",
            "estimated_runtime_seconds",
            "runtime_estimate_source",
            "execution_time_budget_seconds",
            "over_budget_approved",
            "seed",
            "repetitions",
        ):
            table.add_row(key, str(result[key]))
        console.print(table)


@experiments_app.command("create")
def experiment_create(
    specification_path: Path,
    approve_over_budget: bool = typer.Option(False, "--approve-over-budget"),
) -> None:
    service, _specification, prepared = _load_prepared_experiment(
        specification_path,
        approve_over_budget=approve_over_budget,
    )
    over_budget = bool(_plan_summary(prepared, approve_over_budget)["over_budget"])
    experiment_id = service.create(
        prepared,
        over_budget_approved=over_budget and approve_over_budget,
    )
    _emit_json(
        {
            "experiment_id": experiment_id,
            "state": "validated",
            "plan": _plan_summary(prepared, approve_over_budget),
        }
    )


@experiments_app.command("list")
def experiments_list(machine_readable: bool = typer.Option(False, "--json")) -> None:
    with _database().session() as session:
        items = [
            {
                "experiment_id": item.id,
                "name": item.name,
                "state": item.state,
                "created_at": item.created_at.isoformat(),
            }
            for item in ExperimentRepository(session).list_all()
        ]
    if machine_readable:
        _emit_json(items)
        return
    table = Table(title="Experiments")
    table.add_column("ID")
    table.add_column("Name")
    table.add_column("State")
    table.add_column("Created")
    for item in items:
        table.add_row(item["experiment_id"], item["name"], item["state"], item["created_at"])
    console.print(table)


@experiments_app.command("run")
def experiment_run(
    experiment_id: str,
    max_tasks: int | None = typer.Option(None, min=1),
    wait: bool = typer.Option(True, "--wait/--no-wait"),
) -> None:
    database = _database()
    with database.session() as session:
        repository = ExperimentRepository(session)
        record = repository.get(experiment_id)
        if record is None:
            raise typer.BadParameter(f"unknown experiment ID: {experiment_id}")
        if record.state in {"validated", "paused"}:
            repository.queue(experiment_id)
            session.commit()
        elif record.state not in {"queued", "running"}:
            raise typer.BadParameter(f"experiment cannot run from state {record.state}")
    worker = ExperimentWorker(database, get_settings())
    processed = worker.run(experiment_id, max_tasks=max_tasks, wait=wait)
    _emit_json(
        {
            "experiment_id": experiment_id,
            "processed_tasks": processed,
            "summary": experiment_summary(database, experiment_id),
        }
    )


@experiments_app.command("status")
def experiment_status(
    experiment_id: str,
    machine_readable: bool = typer.Option(False, "--json"),
) -> None:
    summary = experiment_summary(_database(), experiment_id)
    if machine_readable:
        _emit_json(summary)
        return
    _render_experiment_summary(summary)


@experiments_app.command("summary")
def experiment_summary_command(
    experiment_id: str,
    machine_readable: bool = typer.Option(False, "--json"),
) -> None:
    summary = experiment_summary(_database(), experiment_id)
    if machine_readable:
        _emit_json(summary)
    else:
        _render_experiment_summary(summary)


def _experiment_transition(experiment_id: str, action: str) -> None:
    with _database().session() as session:
        repository = ExperimentRepository(session)
        if action == "pause":
            repository.pause(experiment_id)
        elif action == "resume":
            repository.resume(experiment_id)
        else:
            repository.cancel(experiment_id)
        record = repository.get(experiment_id)
        if record is None:
            raise typer.BadParameter(f"unknown experiment ID: {experiment_id}")
        session.commit()
        state = record.state
    _emit_json({"experiment_id": experiment_id, "action": action, "state": state})


@experiments_app.command("pause")
def experiment_pause(experiment_id: str) -> None:
    _experiment_transition(experiment_id, "pause")


@experiments_app.command("resume")
def experiment_resume(experiment_id: str) -> None:
    _experiment_transition(experiment_id, "resume")


@experiments_app.command("cancel")
def experiment_cancel(experiment_id: str) -> None:
    _experiment_transition(experiment_id, "cancel")


@experiments_app.command("stats")
def experiment_stats(
    experiment_id: str,
    machine_readable: bool = typer.Option(False, "--json"),
) -> None:
    report = analysis_report(_database(), experiment_id).to_dict()
    if machine_readable:
        _emit_json(report)
        return
    _render_analysis(report)


@experiments_app.command("manifest")
def experiment_manifest(experiment_id: str) -> None:
    _emit_json(create_manifest(_database(), experiment_id))


@experiments_app.command("export")
def experiment_export(
    experiment_id: str,
    destination: Path,
    export_format: str = typer.Option("json", "--format", case_sensitive=False),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    try:
        export_results(
            _database(),
            experiment_id,
            destination,
            format=export_format.lower(),
            overwrite=overwrite,
        )
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"Exported experiment {experiment_id} to {destination}")


@app.command("stats")
def stats_alias(
    experiment_id: str,
    machine_readable: bool = typer.Option(False, "--json"),
) -> None:
    report = analysis_report(_database(), experiment_id).to_dict()
    if machine_readable:
        _emit_json(report)
    else:
        _render_analysis(report)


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


@app.command("dashboard")
def dashboard() -> None:
    """Start the Streamlit dashboard on the configured local interface."""
    from mindtrace.dashboard.presentation import THEME

    settings = get_settings()
    dashboard_path = Path(str(files("mindtrace").joinpath("dashboard", "app.py")))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(dashboard_path),
            "--server.address",
            settings.host,
            "--server.port",
            str(settings.dashboard_port),
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
            *[value for key, setting in THEME.items() for value in (f"--theme.{key}", setting)],
        ],
        check=True,
    )
