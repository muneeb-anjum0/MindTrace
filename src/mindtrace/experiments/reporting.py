from __future__ import annotations

import csv
import hashlib
import html
import json
import os
import platform
import subprocess
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

import numpy as np
from sqlalchemy import select, text

from mindtrace import __version__
from mindtrace.experiments.datasets import DatasetSnapshot
from mindtrace.experiments.evaluation import EvaluationOutcome
from mindtrace.experiments.statistics import AnalysisReport, EvaluationObservation, analyze
from mindtrace.persistence.database import (
    Database,
    ExecutionTelemetry,
    InferenceRequest,
    InferenceResponse,
    ModelRecord,
    RuntimeConfiguration,
)
from mindtrace.persistence.experiment_models import (
    DatasetVersion,
    EvaluationResultRecord,
    ExecutionAttemptRecord,
    ExecutionTaskRecord,
    ExperimentManifestRecord,
    ExperimentRecord,
    PromptVariantRecord,
)

MANIFEST_SCHEMA_VERSION = 4


def analysis_report(database: Database, experiment_id: str) -> AnalysisReport:
    observations: list[EvaluationObservation] = []
    with database.session() as session:
        experiment = session.get(ExperimentRecord, experiment_id)
        if experiment is None:
            raise ValueError(f"unknown experiment ID: {experiment_id}")
        dataset_record = session.get(
            DatasetVersion,
            (experiment.dataset_id, experiment.dataset_version),
        )
        if dataset_record is None:
            raise RuntimeError(
                f"experiment references missing dataset "
                f"{experiment.dataset_id}@{experiment.dataset_version}"
            )
        dataset = DatasetSnapshot.model_validate(dataset_record.content, strict=False)
        case_categories = {case.case_id: case.category for case in dataset.cases}
        tasks = list(
            session.scalars(
                select(ExecutionTaskRecord)
                .where(ExecutionTaskRecord.experiment_id == experiment_id)
                .order_by(ExecutionTaskRecord.ordinal)
            )
        )
        for task in tasks:
            variant = session.get(PromptVariantRecord, task.variant_id)
            if variant is None:
                raise RuntimeError(f"task references missing prompt variant: {task.variant_id}")
            result = session.scalar(
                select(EvaluationResultRecord).where(EvaluationResultRecord.task_id == task.id)
            )
            outcome = EvaluationOutcome(result.outcome) if result is not None else None
            response = (
                session.get(InferenceResponse, task.inference_response_id)
                if task.inference_response_id is not None
                else None
            )
            observations.append(
                EvaluationObservation(
                    model_id=task.model_id,
                    case_id=task.case_id,
                    category=case_categories.get(task.case_id, "unknown"),
                    strategy=variant.strategy,
                    repetition=task.repetition,
                    generation_fingerprint=task.generation_fingerprint,
                    seed=task.seed,
                    meaning_preserving=variant.meaning_preserving,
                    outcome=outcome,
                    duration_seconds=(
                        cast(float | None, response.duration_seconds)
                        if response is not None
                        else None
                    ),
                    throughput_tokens_per_second=(
                        cast(float | None, response.throughput) if response is not None else None
                    ),
                    error_class=task.error_class,
                )
            )
    return analyze(observations, planned_count=len(observations))


def experiment_summary(database: Database, experiment_id: str) -> dict[str, object]:
    with database.session() as session:
        experiment = session.get(ExperimentRecord, experiment_id)
        if experiment is None:
            raise ValueError(f"unknown experiment ID: {experiment_id}")
        tasks = list(
            session.scalars(
                select(ExecutionTaskRecord).where(
                    ExecutionTaskRecord.experiment_id == experiment_id
                )
            )
        )
        state_counts = dict(Counter(task.state for task in tasks))
        durations = [
            cast(float, response.duration_seconds)
            for task in tasks
            if task.inference_response_id is not None
            and (response := session.get(InferenceResponse, task.inference_response_id)) is not None
            and response.duration_seconds is not None
        ]
        started = _utc(experiment.started_at)
        completed = _utc(experiment.completed_at)
        measured_wall_seconds = (
            (completed - started).total_seconds()
            if started is not None and completed is not None
            else None
        )
        summary: dict[str, object] = {
            "experiment_id": experiment.id,
            "name": experiment.name,
            "state": experiment.state,
            "created_at": experiment.created_at.isoformat(),
            "started_at": started.isoformat() if started else None,
            "completed_at": completed.isoformat() if completed else None,
            "planned_tasks": len(tasks),
            "task_states": state_counts,
            "root_seed": experiment.root_seed,
            "estimated_runtime_seconds": experiment.estimated_runtime_seconds,
            "runtime_estimate_source": experiment.runtime_estimate_source,
            "measured_wall_seconds": measured_wall_seconds,
            "mean_inference_duration_seconds": float(np.mean(durations)) if durations else None,
            "failure_summary": experiment.failure_summary,
        }
    summary["analysis"] = analysis_report(database, experiment_id).to_dict()
    return summary


def create_manifest(database: Database, experiment_id: str) -> dict[str, Any]:
    with database.session() as session:
        existing = session.scalar(
            select(ExperimentManifestRecord).where(
                ExperimentManifestRecord.experiment_id == experiment_id
            )
        )
        experiment = session.get(ExperimentRecord, experiment_id)
        if existing is not None:
            if experiment is not None and existing.schema_version < 3:
                # Old manifests labeled versions at export time, not at execution.
                return {
                    **existing.manifest,
                    "evaluator_version": None,
                    "mutation_engine_version": None,
                    "legacy_methodology_notice": (
                        "Legacy labels are unverified; original manifest remains stored."
                    ),
                }
            return existing.manifest
        if experiment is None:
            raise ValueError(f"unknown experiment ID: {experiment_id}")
        if experiment.state not in {"completed", "completed_with_errors", "cancelled", "failed"}:
            raise ValueError(
                "manifest is available only after an experiment reaches a terminal state"
            )
        dataset_record = session.get(
            DatasetVersion,
            (experiment.dataset_id, experiment.dataset_version),
        )
        if dataset_record is None:
            raise RuntimeError(
                f"experiment references missing dataset "
                f"{experiment.dataset_id}@{experiment.dataset_version}"
            )
        dataset = DatasetSnapshot.model_validate(dataset_record.content, strict=False)
        tasks = list(
            session.scalars(
                select(ExecutionTaskRecord)
                .where(ExecutionTaskRecord.experiment_id == experiment_id)
                .order_by(ExecutionTaskRecord.ordinal)
            )
        )
        model_ids = sorted(experiment.model_snapshots)
        models: list[dict[str, object]] = []
        for model_id in model_ids:
            model = session.get(ModelRecord, model_id)
            models.append(
                {
                    "model_id": model_id,
                    "fingerprint": experiment.model_snapshots[model_id],
                    "filename": cast(str, model.filename) if model is not None else None,
                    "architecture": cast(str | None, model.architecture)
                    if model is not None
                    else None,
                    "quantization": cast(str | None, model.quantization)
                    if model is not None
                    else None,
                }
            )
        runtime_versions: list[str | None] = list(
            session.scalars(
                select(ExecutionTelemetry.runtime_version)
                .join(
                    InferenceRequest,
                    InferenceRequest.id == ExecutionTelemetry.request_id,
                )
                .join(
                    ExecutionAttemptRecord,
                    ExecutionAttemptRecord.request_id == InferenceRequest.id,
                )
                .join(
                    ExecutionTaskRecord,
                    ExecutionTaskRecord.id == ExecutionAttemptRecord.task_id,
                )
                .where(ExecutionTaskRecord.experiment_id == experiment_id)
            )
        )
        runtime_query = (
            select(
                RuntimeConfiguration,
                ExecutionTaskRecord.id,
                ExecutionAttemptRecord.attempt_number,
            )
            .join(
                ExecutionAttemptRecord,
                ExecutionAttemptRecord.request_id == RuntimeConfiguration.request_id,
            )
            .join(
                ExecutionTaskRecord,
                ExecutionTaskRecord.id == ExecutionAttemptRecord.task_id,
            )
            .where(ExecutionTaskRecord.experiment_id == experiment_id)
            .order_by(ExecutionTaskRecord.ordinal, ExecutionAttemptRecord.attempt_number)
        )
        runtime_configurations = [
            {
                "task_id": task_id,
                "attempt_number": attempt_number,
                "endpoint": _safe_endpoint(cast(str, config.server_url)),
                "runtime_version": cast(str | None, config.runtime_version),
                "gpu_layers": cast(int, config.gpu_layers),
                "context_size": cast(int, config.context_size),
                "parallel_slots": cast(int | None, config.parallel_slots),
                "server_context_size": cast(int | None, config.server_context_size),
                "binary": (
                    Path(cast(str, config.binary_path)).name
                    if config.binary_path is not None
                    else None
                ),
            }
            for config, task_id, attempt_number in session.execute(runtime_query)
        ]
        task_identity: list[dict[str, object]] = []
        for task in tasks:
            variant = session.get(PromptVariantRecord, task.variant_id)
            if variant is None:
                raise RuntimeError(f"task references missing prompt variant: {task.variant_id}")
            task_identity.append(
                {
                    "task_id": task.id,
                    "ordinal": task.ordinal,
                    "model_id": task.model_id,
                    "model_fingerprint": task.model_fingerprint,
                    "case_id": task.case_id,
                    "variant_id": task.variant_id,
                    "mutation_strategy": variant.strategy,
                    "mutation_parameters": variant.parameters,
                    "meaning_preserving": variant.meaning_preserving,
                    "prompt": variant.prompt,
                    "generation_config": task.generation_config,
                    "generation_fingerprint": task.generation_fingerprint,
                    "repetition": task.repetition,
                    "seed": task.seed,
                    "evaluator": task.evaluator,
                }
            )
        evaluation_outcomes = dict(
            Counter(
                session.scalars(
                    select(EvaluationResultRecord.outcome)
                    .join(
                        ExecutionTaskRecord,
                        ExecutionTaskRecord.id == EvaluationResultRecord.task_id,
                    )
                    .where(ExecutionTaskRecord.experiment_id == experiment_id)
                )
            )
        )
        evaluator_versions = list(
            session.scalars(
                select(EvaluationResultRecord.evaluator_version)
                .join(ExecutionTaskRecord, ExecutionTaskRecord.id == EvaluationResultRecord.task_id)
                .where(ExecutionTaskRecord.experiment_id == experiment_id)
            )
        )
        known_versions = sorted({version for version in evaluator_versions if version is not None})
        seed_schedule_fingerprint = _sha256(task_identity)
        revision: str = cast(
            str,
            session.execute(text("SELECT version_num FROM alembic_version")).scalar_one(),
        )
        hardware, hardware_error = _hardware_snapshot()
        manifest: dict[str, Any] = {
            "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
            "mindtrace_version": __version__,
            "evaluator_version": (
                known_versions[0]
                if len(known_versions) == 1 and None not in evaluator_versions
                else None
            ),
            "mutation_engine_version": experiment.mutation_engine_version,
            "evaluation_provenance": {
                "planned_version": experiment.evaluator_version,
                "versions": known_versions,
                "unknown_count": evaluator_versions.count(None),
                "matches_plan": (
                    experiment.evaluator_version is not None
                    and all(
                        version == experiment.evaluator_version for version in evaluator_versions
                    )
                ),
                "mixed": len(known_versions) > 1
                or (bool(known_versions) and None in evaluator_versions),
            },
            "experiment": {
                "id": experiment.id,
                "name": experiment.name,
                "state": experiment.state,
                "specification": experiment.specification,
                "specification_fingerprint": experiment.specification_fingerprint,
                "root_seed": experiment.root_seed,
                "created_at": experiment.created_at.isoformat(),
                "started_at": (
                    _iso(experiment.started_at) if experiment.started_at is not None else None
                ),
                "completed_at": (
                    _iso(experiment.completed_at) if experiment.completed_at is not None else None
                ),
                "over_budget_approved": experiment.over_budget_approved,
                "execution_time_budget_seconds": experiment.execution_time_budget_seconds,
                "estimated_runtime_seconds": experiment.estimated_runtime_seconds,
                "runtime_estimate_source": experiment.runtime_estimate_source,
            },
            "dataset": {
                "dataset_id": dataset.dataset_id,
                "version": dataset.version,
                "fingerprint": dataset.fingerprint(),
                "case_count": len(dataset.cases),
                "snapshot": dataset.model_dump(mode="json"),
            },
            "models": models,
            "execution": {
                "migration_revision": revision,
                "planned_task_count": len(tasks),
                "task_states": dict(Counter(task.state for task in tasks)),
                "evaluation_outcomes": evaluation_outcomes,
                "task_seed_schedule_fingerprint": seed_schedule_fingerprint,
                "task_schedule": task_identity,
                "task_seed_algorithm": "sha256-derived signed-64-bit seed",
                "runtime_versions": (
                    sorted(set(runtime_versions), key=lambda value: value or "") or [None]
                ),
                "runtime_configurations": runtime_configurations,
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "hardware": hardware,
                "hardware_diagnostic_error": hardware_error,
            },
        }
        fingerprint_value = _sha256(manifest)
        session.add(
            ExperimentManifestRecord(
                experiment_id=experiment_id,
                schema_version=MANIFEST_SCHEMA_VERSION,
                fingerprint=fingerprint_value,
                manifest=manifest,
                created_at=datetime.now(UTC),
            )
        )
        session.commit()
        return manifest


def export_results(
    database: Database,
    experiment_id: str,
    path: Path,
    *,
    format: str,
    overwrite: bool = False,
) -> None:
    if format not in {"json", "csv", "markdown"}:
        raise ValueError("export format must be json, csv, or markdown")
    manifest = create_manifest(database, experiment_id)
    rows = _result_rows(database, experiment_id)
    if format == "json":
        _atomic_write(
            path,
            json.dumps({"manifest": manifest, "results": rows}, indent=2),
            overwrite,
        )
        return
    if format == "markdown":
        analysis = analysis_report(database, experiment_id).to_dict()
        groups = cast(dict[str, dict[str, Any]], analysis["groups"])
        lines = [
            f"# Experiment report: {_markdown_cell(str(manifest['experiment']['name']))}",
            "",
            f"- Experiment ID: `{experiment_id}`",
            f"- State: `{manifest['experiment']['state']}`",
            f"- Dataset: `{manifest['dataset']['dataset_id']}@{manifest['dataset']['version']}`",
            f"- Planned tasks: {manifest['execution']['planned_task_count']}",
            "",
            "## Accuracy by model, category, and strategy",
            "",
            "| Group | Meaning-preserving | Correct | Incorrect | Accuracy | "
            "95% case-cluster interval | Coverage |",
            "| --- | --- | ---: | ---: | ---: | --- | ---: |",
        ]
        for group, values in sorted(groups.items()):
            interval = (
                f"{values['accuracy_ci_lower']}–{values['accuracy_ci_upper']}"
                if values["accuracy_ci_lower"] is not None
                else "unavailable"
            )
            lines.append(
                "| "
                + " | ".join(
                    (
                        _markdown_cell(group),
                        str(values["meaning_preserving"]),
                        str(values["correct"]),
                        str(values["incorrect"]),
                        str(values["accuracy"]),
                        interval,
                        str(values["coverage"]),
                    )
                )
                + " |"
            )
        lines.extend(
            [
                "",
                "## Interpretation",
                "",
                "Accuracy excludes ambiguous, unparseable, unsupported, and failed tasks. "
                "Intervals resample independent dataset cases; see the project statistical "
                "methodology for denominators and comparison limitations.",
                "",
                f"Total persisted task rows: {len(rows)}.",
            ]
        )
        _atomic_write(path, "\n".join(lines) + "\n", overwrite)
        return
    fields = [
        "task_id",
        "model_id",
        "model_fingerprint",
        "case_id",
        "category",
        "strategy",
        "repetition",
        "seed",
        "generation_config",
        "state",
        "outcome",
        "score",
        "response",
        "duration_seconds",
        "throughput_tokens_per_second",
        "error_class",
        "error_message",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_csv(path, fields, rows, overwrite)


def _result_rows(database: Database, experiment_id: str) -> list[dict[str, Any]]:
    with database.session() as session:
        experiment = session.get(ExperimentRecord, experiment_id)
        if experiment is None:
            raise ValueError(f"unknown experiment ID: {experiment_id}")
        dataset_record = session.get(
            DatasetVersion,
            (experiment.dataset_id, experiment.dataset_version),
        )
        if dataset_record is None:
            raise RuntimeError("experiment dataset snapshot is unavailable")
        dataset = DatasetSnapshot.model_validate(dataset_record.content, strict=False)
        categories = {case.case_id: case.category for case in dataset.cases}
        tasks = list(
            session.scalars(
                select(ExecutionTaskRecord)
                .where(ExecutionTaskRecord.experiment_id == experiment_id)
                .order_by(ExecutionTaskRecord.ordinal)
            )
        )
        rows: list[dict[str, Any]] = []
        for task in tasks:
            variant = session.get(PromptVariantRecord, task.variant_id)
            if variant is None:
                raise RuntimeError(f"task references missing prompt variant: {task.variant_id}")
            result = session.scalar(
                select(EvaluationResultRecord).where(EvaluationResultRecord.task_id == task.id)
            )
            response = (
                session.get(InferenceResponse, task.inference_response_id)
                if task.inference_response_id is not None
                else None
            )
            rows.append(
                {
                    "task_id": task.id,
                    "model_id": task.model_id,
                    "model_fingerprint": task.model_fingerprint,
                    "case_id": task.case_id,
                    "category": categories.get(task.case_id),
                    "strategy": variant.strategy,
                    "repetition": task.repetition,
                    "seed": task.seed,
                    "generation_config": task.generation_config,
                    "state": task.state,
                    "outcome": result.outcome if result is not None else None,
                    "score": result.score if result is not None else None,
                    "response": cast(str, response.content) if response is not None else None,
                    "duration_seconds": (
                        cast(float | None, response.duration_seconds)
                        if response is not None
                        else None
                    ),
                    "throughput_tokens_per_second": (
                        cast(float | None, response.throughput) if response is not None else None
                    ),
                    "error_class": task.error_class,
                    "error_message": task.error_message,
                }
            )
        return rows


def _atomic_write(path: Path, content: str, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
        if overwrite:
            os.replace(temporary_path, path)
        else:
            os.link(temporary_path, path)
            temporary_path.unlink()
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _atomic_write_csv(
    path: Path,
    fields: list[str],
    rows: list[dict[str, Any]],
    overwrite: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            writer = csv.DictWriter(temporary, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: _safe_csv_value(value) for key, value in row.items()})
            temporary.flush()
            os.fsync(temporary.fileno())
        if overwrite:
            os.replace(temporary_path, path)
        else:
            os.link(temporary_path, path)
            temporary_path.unlink()
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _safe_csv_value(value: Any) -> Any:
    if isinstance(value, dict | list):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return f"'{value}"
    return value


def _markdown_cell(value: str) -> str:
    return html.escape(value, quote=True).replace("|", "&#124;").replace("\n", " ")


def _safe_endpoint(value: str) -> str | None:
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    if not parsed.scheme or hostname is None:
        return None
    host = f"[{hostname}]" if ":" in hostname else hostname
    port_suffix = f":{port}" if port is not None else ""
    return f"{parsed.scheme}://{host}{port_suffix}"


def _sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _iso(value: datetime | None) -> str | None:
    normalized = _utc(value)
    return normalized.isoformat() if normalized is not None else None


def _hardware_snapshot() -> tuple[dict[str, str | None], str | None]:
    hardware: dict[str, str | None] = {
        "cpu": platform.processor() or None,
        "gpu": None,
        "gpu_memory": None,
        "gpu_driver": None,
    }
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return hardware, str(exc)
    if result.returncode != 0:
        return hardware, result.stderr.strip() or f"nvidia-smi exited with {result.returncode}"
    lines = result.stdout.splitlines()
    if not lines:
        return hardware, "nvidia-smi returned no GPU identity"
    fields = [field.strip() for field in lines[0].split(",")]
    if len(fields) != 3:
        return hardware, "nvidia-smi returned an unexpected GPU identity response"
    hardware["gpu"], hardware["gpu_memory"], hardware["gpu_driver"] = fields
    return hardware, None
