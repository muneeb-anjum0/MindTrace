from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import subprocess
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from mindtrace import __version__
from mindtrace.api.dependencies import get_database, get_settings
from mindtrace.api.main import create_app
from mindtrace.config.settings import Settings
from mindtrace.experiments.datasets import DatasetSnapshot, load_seed_dataset
from mindtrace.experiments.evaluation import EVALUATOR_VERSION, EvaluationOutcome, EvaluatorRegistry
from mindtrace.experiments.planner import plan_experiment
from mindtrace.experiments.reporting import export_results
from mindtrace.experiments.specification import ExperimentSpecification
from mindtrace.experiments.statistics import EvaluationObservation, analyze
from mindtrace.inference.discovery import fingerprint
from mindtrace.inference.llama import InferenceResult, LlamaCppAdapter
from mindtrace.persistence.database import Database, ModelRecord
from mindtrace.persistence.experiment_models import ExecutionTaskRecord, WorkerLeaseRecord
from mindtrace.persistence.experiment_repositories import ExperimentRepository
from mindtrace.persistence.task_queue import TaskQueue

ROOT = Path(__file__).resolve().parents[1]


def _summary(samples: list[float], *, unit: str = "seconds") -> dict[str, float | int]:
    if not samples:
        raise ValueError("benchmark summary requires at least one measured sample")
    ordered = sorted(samples)
    percentile_index = max(0, math.ceil(len(ordered) * 0.95) - 1)
    return {
        "sample_count": len(ordered),
        f"minimum_{unit}": ordered[0],
        f"median_{unit}": statistics.median(ordered),
        f"p95_{unit}": ordered[percentile_index],
        f"maximum_{unit}": ordered[-1],
    }


def _measure(
    operation: Callable[[], Any],
    *,
    warmups: int,
    samples: int,
) -> list[float]:
    for _ in range(warmups):
        operation()
    measurements: list[float] = []
    for _ in range(samples):
        started = time.perf_counter()
        operation()
        measurements.append(time.perf_counter() - started)
    return measurements


def _specification(
    dataset: DatasetSnapshot,
    task_count: int,
) -> ExperimentSpecification:
    return ExperimentSpecification.model_validate(
        {
            "spec_version": 1,
            "name": "MindTrace application benchmark",
            "dataset_id": dataset.dataset_id,
            "dataset_version": dataset.version,
            "case_ids": ["fact-001"],
            "model_ids": ["benchmark-model"],
            "seed": 2026,
            "repetitions": task_count,
            "generation_configs": [{"max_tokens": 16, "temperature": 0.0, "top_p": 1.0}],
            "max_inference_count": task_count,
            "retry_policy": {
                "max_attempts": 1,
                "initial_backoff_seconds": 1,
                "max_backoff_seconds": 1,
            },
        },
        strict=True,
    )


def _measure_api(
    database: Database,
    settings: Settings,
    *,
    warmups: int,
    samples: int,
) -> list[float]:
    application = create_app()
    application.dependency_overrides[get_database] = lambda: database
    application.dependency_overrides[get_settings] = lambda: settings
    try:
        with TestClient(application, base_url="http://127.0.0.1") as client:
            for _ in range(warmups):
                response = client.get("/health/live")
                response.raise_for_status()
            measurements: list[float] = []
            for _ in range(samples):
                started = time.perf_counter()
                response = client.get("/health/live")
                elapsed = time.perf_counter() - started
                response.raise_for_status()
                measurements.append(elapsed)
            return measurements
    finally:
        application.dependency_overrides.clear()


def _benchmark_application(samples: int, warmups: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="mindtrace-benchmark-") as temporary:
        directory = Path(temporary)
        database_url = f"sqlite:///{directory / 'benchmark.db'}"
        alembic_config = Config(str(ROOT / "alembic.ini"))
        alembic_config.set_main_option("script_location", str(ROOT / "migrations"))
        alembic_config.attributes["database_url"] = database_url
        command.upgrade(alembic_config, "head")
        database = Database(database_url)
        settings = Settings(_env_file=None, database_url=database_url, model_dirs=[])
        dataset = load_seed_dataset()
        task_count = samples + warmups
        specification = _specification(dataset, task_count)
        model_path = directory / "benchmark-placeholder.gguf"
        model_path.write_bytes(b"synthetic model fingerprint fixture; no inference")
        model_fingerprint = fingerprint(model_path, directory / "fingerprints")
        with database.session() as session:
            session.add(
                ModelRecord(
                    id="benchmark-model",
                    path=str(model_path.resolve()),
                    filename=model_path.name,
                    file_size=model_path.stat().st_size,
                    architecture="benchmark-fixture",
                    quantization=None,
                    parameter_count=None,
                    context_length=1024,
                    chat_template_available=False,
                    compatibility="synthetic application benchmark only",
                    fingerprint=f"sha256:{model_fingerprint}",
                    is_multimodal_projector=False,
                    discovered_at=datetime.now(UTC),
                )
            )
            session.commit()

        dataset_fingerprint = {"benchmark-model": f"sha256:{model_fingerprint}"}
        planning = _measure(
            lambda: plan_experiment(specification, dataset, dataset_fingerprint),
            warmups=warmups,
            samples=samples,
        )
        plan = plan_experiment(specification, dataset, dataset_fingerprint)

        queue_started = time.perf_counter()
        with database.session() as session:
            repository = ExperimentRepository(session)
            experiment_id = repository.create(specification, dataset, plan)
            repository.queue(experiment_id)
            session.commit()
        queue_enqueue_seconds = time.perf_counter() - queue_started

        api_latency = _measure_api(
            database,
            settings,
            warmups=warmups,
            samples=samples,
        )
        case = next(case for case in dataset.cases if case.case_id == "fact-001")
        synthetic_response = case.expected_answer or case.accepted_answers[0]
        evaluator = EvaluatorRegistry()
        evaluation_measurements = _measure(
            lambda: evaluator.evaluate(case, synthetic_response),
            warmups=warmups,
            samples=samples * task_count,
        )
        eval_elapsed = sum(evaluation_measurements)

        queue_claims: list[float] = []
        persistence_timings: list[float] = []
        worker_id = "benchmark-worker"
        for index in range(task_count):
            claim_started = time.perf_counter()
            with database.session() as session:
                task_id = TaskQueue(session).claim_next(
                    worker_id,
                    lease_seconds=60,
                    experiment_id=experiment_id,
                )
            claim_elapsed = time.perf_counter() - claim_started
            if task_id is None:
                raise RuntimeError("benchmark queue did not return an expected task")
            queue_claims.append(claim_elapsed)
            with database.session() as session:
                queue = TaskQueue(session)
                queue.mark_running(worker_id, task_id)
                queue.persist_request(
                    worker_id,
                    task_id,
                    request_id=f"benchmark-request-{index}",
                    model_id="benchmark-model",
                    prompt=case.baseline_prompt,
                    generation_config={"max_tokens": 16, "temperature": 0.0, "top_p": 1.0},
                )
                persistence_started = time.perf_counter()
                queue.persist_inference(
                    worker_id,
                    task_id,
                    InferenceResult(
                        request_id=f"benchmark-request-{index}",
                        content=synthetic_response,
                        prompt_tokens=8,
                        completion_tokens=max(1, len(synthetic_response.split())),
                        duration_seconds=0.001,
                        first_token_seconds=None,
                        throughput=1000.0,
                        raw={"benchmark_fixture": True},
                    ),
                    runtime_version="synthetic benchmark provider",
                    cpu_fallback=True,
                    server_url="http://127.0.0.1:0",
                    binary_path=None,
                    gpu_layers=0,
                    context_size=1024,
                )
                persistence_timings.append(time.perf_counter() - persistence_started)
                result = evaluator.evaluate(case, synthetic_response)
                queue.complete(
                    worker_id,
                    task_id,
                    evaluator=result.evaluator,
                    evaluator_version=EVALUATOR_VERSION,
                    outcome=result.outcome.value,
                    score=result.score,
                    extracted_answer=result.extracted_answer,
                    evidence=result.evidence,
                    details=result.details,
                )

        # Measure only the expired-lease recovery and re-claim transaction. Fixture
        # creation and simulated expiry are deliberately outside the timed region.
        recovery_timings: list[float] = []
        recovery_spec = _specification(dataset, 1).model_copy(
            update={
                "retry_policy": specification.retry_policy.model_copy(update={"max_attempts": 2})
            }
        )
        recovery_plan = plan_experiment(recovery_spec, dataset, dataset_fingerprint)
        for index in range(task_count):
            with database.session() as session:
                repository = ExperimentRepository(session)
                recovery_id = repository.create(recovery_spec, dataset, recovery_plan)
                repository.queue(recovery_id)
                session.commit()
            with database.session() as session:
                recovery_task = TaskQueue(session).claim_next(
                    f"old-{index}", experiment_id=recovery_id
                )
            if recovery_task is None:
                raise RuntimeError("recovery fixture could not claim task")
            with database.session() as session:
                task = session.get(ExecutionTaskRecord, recovery_task)
                lease = session.get(WorkerLeaseRecord, 1)
                if task is None or lease is None:
                    raise RuntimeError("recovery fixture lost task or lease")
                task.lease_expires_at = 0
                lease.expires_at = 0
                session.commit()
            started = time.perf_counter()
            with database.session() as session:
                recovered = TaskQueue(session).claim_next(f"new-{index}", experiment_id=recovery_id)
            recovery_timings.append(time.perf_counter() - started)
            if recovered != recovery_task:
                raise RuntimeError("expired task was not recovered")
            with database.session() as session:
                TaskQueue(session).mark_cancelled(f"new-{index}", recovery_task)

        observations = [
            EvaluationObservation(
                model_id="benchmark-model",
                case_id=item.case_id,
                category=item.category,
                strategy="baseline",
                repetition=0,
                generation_fingerprint="benchmark-generation",
                outcome=EvaluationOutcome.CORRECT,
                duration_seconds=0.001,
                throughput_tokens_per_second=1000.0,
                error_class=None,
                seed=index,
                meaning_preserving=True,
            )
            for index, item in enumerate(dataset.cases[: min(12, len(dataset.cases))])
        ]
        statistics_measurements = _measure(
            lambda: analyze(observations, planned_count=len(observations)),
            warmups=warmups,
            samples=samples,
        )

        export_measurements: dict[str, dict[str, float | int]] = {}
        for export_format in ("json", "csv", "markdown"):
            destination = directory / f"benchmark.{export_format}"
            timings = _measure(
                lambda fmt=export_format, path=destination: export_results(
                    database,
                    experiment_id,
                    path,
                    format=fmt,
                    overwrite=True,
                ),
                warmups=warmups,
                samples=samples,
            )
            export_measurements[export_format] = _summary(timings)

        database.engine.dispose()
        return {
            "measurement_scope": (
                "Application overhead only. The persisted model is a synthetic fixture; "
                "queue execution uses deterministic synthetic responses."
            ),
            "api_latency": {
                "method": "FastAPI TestClient /health/live; in-process ASGI, not TCP latency",
                **_summary(api_latency),
            },
            "planning": _summary(planning),
            "queue_enqueue": {
                "sample_count": 1,
                "duration_seconds": queue_enqueue_seconds,
            },
            "queue_claim": _summary(queue_claims[warmups:]),
            "persist_response_and_telemetry": _summary(persistence_timings[warmups:]),
            "expired_lease_recovery_and_claim": _summary(recovery_timings[warmups:]),
            "evaluation": {
                **_summary(evaluation_measurements),
                "evaluations_per_second": (
                    len(evaluation_measurements) / eval_elapsed if eval_elapsed else None
                ),
            },
            "statistics": _summary(statistics_measurements),
            "exports": export_measurements,
            "synthetic_task_count": task_count,
            "synthetic_model_fingerprint": f"sha256:{model_fingerprint}",
        }


def _hardware() -> dict[str, str | None]:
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
        return {"gpu": None, "gpu_memory": None, "gpu_driver": None}
    if result.returncode != 0 or not result.stdout.strip():
        return {"gpu": None, "gpu_memory": None, "gpu_driver": None}
    values = [value.strip() for value in result.stdout.splitlines()[0].split(",")]
    if len(values) != 3:
        return {"gpu": None, "gpu_memory": None, "gpu_driver": None}
    return {"gpu": values[0], "gpu_memory": values[1], "gpu_driver": values[2]}


def _benchmark_inference(args: argparse.Namespace) -> dict[str, Any]:
    if args.model is None:
        return {"status": "not_run", "reason": "provide --model to run real local inference"}
    model_path = args.model.expanduser().resolve(strict=True)
    settings = Settings(_env_file=None)
    gpu_layers = 0 if args.backend == "cpu" else args.gpu_layers
    adapter = LlamaCppAdapter(
        settings.llama_server_url,
        settings.llama_server_binary,
        settings.llama_server_port,
        gpu_layers,
        args.context_size,
        settings.inference_timeout_seconds,
    )
    latencies: list[float] = []
    throughputs: list[float] = []
    try:
        load_started = time.perf_counter()
        adapter.start(model_path)
        load_seconds = time.perf_counter() - load_started
        runtime_version = adapter.runtime_version()
        for _ in range(args.warmups):
            adapter.infer(
                args.prompt,
                chat_template_available=False,
                max_tokens=args.max_tokens,
                temperature=0.0,
                top_p=1.0,
                seed=args.seed,
            )
        for index in range(args.samples):
            result = adapter.infer(
                args.prompt,
                chat_template_available=False,
                max_tokens=args.max_tokens,
                temperature=0.0,
                top_p=1.0,
                seed=args.seed,
                request_id=f"benchmark-{index}",
            )
            latencies.append(result.duration_seconds)
            if result.throughput is not None:
                throughputs.append(result.throughput)
    finally:
        adapter.stop()
    return {
        "status": "measured",
        "model_filename": model_path.name,
        "model_size_bytes": model_path.stat().st_size,
        "backend": args.backend,
        "runtime_version": runtime_version,
        "model_startup_seconds": load_seconds,
        "gpu_layers": gpu_layers,
        "context_size": args.context_size,
        "max_tokens": args.max_tokens,
        "prompt": args.prompt,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": args.seed,
        "warmup_count": args.warmups,
        "latency": _summary(latencies),
        "end_to_end_completion_tokens_per_second": (
            _summary(throughputs, unit="tokens_per_second") if throughputs else None
        ),
    }


def _cpu_name() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith(("model name", "hardware")) and ":" in line:
                return line.split(":", maxsplit=1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproducible MindTrace application/inference benchmarks"
    )
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--gpu-layers", type=int, default=-1)
    parser.add_argument("--context-size", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--prompt",
        default="Answer with one word: which planet is known as the Red Planet?",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.samples < 1 or args.warmups < 0:
        parser.error("--samples must be positive and --warmups cannot be negative")

    report = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "mindtrace_version": __version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu": _cpu_name(),
        **_hardware(),
        "sample_count": args.samples,
        "warmup_count": args.warmups,
        "application_overhead": _benchmark_application(args.samples, args.warmups),
        "local_inference": _benchmark_inference(args),
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is None:
        print(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Benchmark report written to {args.output}")


if __name__ == "__main__":
    main()
