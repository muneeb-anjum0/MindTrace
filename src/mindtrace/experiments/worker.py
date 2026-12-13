from __future__ import annotations

import os
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, cast

from sqlalchemy import select
from sqlalchemy.orm import Session

from mindtrace.config.settings import Settings
from mindtrace.experiments.datasets import DatasetCase, DatasetSnapshot
from mindtrace.experiments.evaluation import EVALUATOR_VERSION, EvaluationResult, EvaluatorRegistry
from mindtrace.experiments.scheduling import CapacityDecision, system_capacity
from mindtrace.experiments.specification import ExperimentSpecification
from mindtrace.inference.discovery import fingerprint
from mindtrace.inference.llama import (
    InferenceError,
    InferenceResult,
    LlamaCppAdapter,
)
from mindtrace.persistence.database import (
    Database,
    InferenceResponse,
    ModelRecord,
)
from mindtrace.persistence.experiment_models import (
    DatasetVersion,
    ExecutionTaskRecord,
    ExperimentEventRecord,
    ExperimentRecord,
    PromptVariantRecord,
)
from mindtrace.persistence.experiment_repositories import ExperimentRepository
from mindtrace.persistence.task_queue import TaskQueue, WorkerLeaseLostError


class InferenceProvider(Protocol):
    def start(self, model_path: Path) -> None: ...

    def infer(
        self,
        prompt: str,
        *,
        chat_template_available: bool,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        request_id: str,
    ) -> InferenceResult: ...

    def runtime_version(self) -> str | None: ...

    def stop(self) -> None: ...


class Evaluator(Protocol):
    def evaluate(self, case: DatasetCase, response: str) -> EvaluationResult: ...


ProviderFactory = Callable[[Path, int, float], InferenceProvider]


@dataclass(frozen=True)
class TaskContext:
    task: ExecutionTaskRecord
    experiment: ExperimentRecord
    model_path: Path
    model_fingerprint: str
    chat_template_available: bool
    case: DatasetCase
    prompt: str
    generation_config: dict[str, int | float]
    context_size: int
    request_timeout_seconds: float


class ExperimentWorker:
    TERMINAL_EXPERIMENT_STATES = frozenset(
        {"cancelled", "completed", "completed_with_errors", "failed", "paused"}
    )
    RUNNABLE_EXPERIMENT_STATES = frozenset({"queued", "running", "pausing", "cancelling"})

    def __init__(
        self,
        database: Database,
        settings: Settings,
        *,
        provider_factory: ProviderFactory | None = None,
        evaluator: Evaluator | None = None,
        worker_id: str | None = None,
        fingerprint_cache_dir: Path = Path("data/cache"),
        lease_seconds: float = 60.0,
        capacity_provider: Callable[[Path, int], CapacityDecision] | None = None,
    ) -> None:
        self.database = database
        self.settings = settings
        self._custom_provider = provider_factory is not None
        self.capacity_provider = capacity_provider
        self.provider_factory = provider_factory or self._llama_provider
        self.evaluator = evaluator or EvaluatorRegistry()
        self._worker_label = str(worker_id or os.getpid())
        self.worker_id = f"{self._worker_label}-{uuid.uuid4().hex}"
        self._run_lock = threading.Lock()
        self._provider_lock = threading.Lock()
        self._parallel_slots = 1
        self._provider_slots: int | None = None
        self._execution_slots = 1
        self.fingerprint_cache_dir = fingerprint_cache_dir
        self.lease_seconds = lease_seconds
        self._provider: InferenceProvider | None = None
        self._provider_model_id: str | None = None
        self._provider_model_fingerprint: str | None = None

    def run(
        self,
        experiment_id: str,
        *,
        max_tasks: int | None = None,
        wait: bool = True,
    ) -> int:
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("an experiment worker instance cannot run concurrently")
        processed = 0
        try:
            while max_tasks is None or processed < max_tasks:
                next_owner = f"{self._worker_label}-{uuid.uuid4().hex}"
                with self.database.session() as session:
                    TaskQueue(session).rotate_idle_owner(self.worker_id, next_owner)
                self.worker_id = next_owner
                with self.database.session() as session:
                    task_id = TaskQueue(session, keep_worker_lease=True).claim_next(
                        self.worker_id,
                        lease_seconds=self.lease_seconds,
                        experiment_id=experiment_id,
                    )
                if task_id is not None:
                    decision = self._capacity_for(task_id)
                    limit = decision.slots
                    if max_tasks is not None:
                        limit = min(limit, max_tasks - processed)
                    if limit == 1:
                        self._parallel_slots = 1
                        self._execution_slots = 1
                        self._record_capacity(experiment_id, 1, decision)
                        self._execute(task_id)
                        processed += 1
                        continue
                    guard = _Heartbeat(self.database, self.worker_id, task_id, self.lease_seconds)
                    task_ids = [task_id]
                    try:
                        context = self._load_context(task_id)
                        self._parallel_slots = limit
                        provider = self._provider_for(context)
                        if isinstance(provider, LlamaCppAdapter):
                            limit = min(limit, provider.parallel_capacity())
                        self._execution_slots = limit
                        task_ids = [task_id]
                        self._record_capacity(experiment_id, limit, decision)
                        for _ in range(limit - 1):
                            with self.database.session() as session:
                                next_id = TaskQueue(session, keep_worker_lease=True).claim_next(
                                    self.worker_id,
                                    lease_seconds=self.lease_seconds,
                                    experiment_id=experiment_id,
                                    max_active=limit,
                                    model_id=context.task.model_id,
                                )
                            if next_id is None:
                                break
                            task_ids.append(next_id)
                        guard.check()
                    except WorkerLeaseLostError:
                        raise
                    except Exception as error:
                        for claimed_id in task_ids:
                            self._record_task_failure(
                                claimed_id, error, None, context=None, record_runtime_error=False
                            )
                        if isinstance(error, InferenceError):
                            processed += len(task_ids)
                            continue
                        raise
                    finally:
                        guard.stop()
                    if len(task_ids) == 1:
                        self._execute(task_id)
                    else:
                        with ThreadPoolExecutor(
                            max_workers=limit, thread_name_prefix="mindtrace-task"
                        ) as pool:
                            futures = [pool.submit(self._execute, current) for current in task_ids]
                            first_error: BaseException | None = None
                            for future in futures:
                                try:
                                    future.result()
                                except BaseException as error:
                                    first_error = first_error or error
                            if first_error is not None:
                                raise first_error
                    processed += len(task_ids)
                    continue
                with self.database.session() as session:
                    repository = ExperimentRepository(session)
                    experiment = repository.get(experiment_id)
                    if experiment is None:
                        raise ValueError(f"unknown experiment ID: {experiment_id}")
                    if experiment.state in self.TERMINAL_EXPERIMENT_STATES:
                        break
                    if experiment.state not in self.RUNNABLE_EXPERIMENT_STATES:
                        raise RuntimeError(
                            f"experiment {experiment_id} is not runnable from state "
                            f"{experiment.state}"
                        )
                    delay = self._next_task_delay(session, experiment_id)
                if not wait:
                    break
                time.sleep(min(max(delay, 0.05), 1.0))
        finally:
            try:
                try:
                    self._close_provider()
                finally:
                    with self.database.session() as session:
                        TaskQueue(session).release_idle_owner(self.worker_id)
            finally:
                self._run_lock.release()
        return processed

    def _record_capacity(self, experiment_id: str, slots: int, decision: CapacityDecision) -> None:
        with self.database.session() as session:
            session.add(
                ExperimentEventRecord(
                    experiment_id=experiment_id,
                    event_type="worker.capacity",
                    payload={
                        "slots": slots,
                        "reason": decision.reason,
                        "scheduler_version": "adaptive-slots-v1",
                        "available_memory_bytes": decision.available_memory_bytes,
                        "available_gpu_memory_bytes": decision.available_gpu_memory_bytes,
                    },
                    occurred_at=datetime.now(UTC),
                )
            )
            session.commit()

    def _capacity_for(self, task_id: str) -> CapacityDecision:
        if self._custom_provider and self.capacity_provider is None:
            return CapacityDecision(1, "Custom provider: serial fallback")
        try:
            context = self._load_context(task_id)
            if self.capacity_provider is not None:
                decision = self.capacity_provider(context.model_path, context.context_size)
            else:
                decision = system_capacity(
                    context.model_path,
                    context.context_size,
                    self.settings.worker_max_concurrency,
                    self.settings.gpu_layers != 0,
                )
            return CapacityDecision(
                max(1, min(5, self.settings.worker_max_concurrency, decision.slots)),
                decision.reason,
                decision.available_memory_bytes,
                decision.available_gpu_memory_bytes,
            )
        except Exception:
            # Execute through the normal failure path so bad inputs are durably recorded.
            return CapacityDecision(1, "Input validation requires serial failure handling")

    def _execute(self, task_id: str) -> None:
        heartbeat = _Heartbeat(
            self.database,
            self.worker_id,
            task_id,
            self.lease_seconds,
        )
        request_id: str | None = None
        context: TaskContext | None = None
        inference_completed = False
        try:
            context = self._load_context(task_id)
            if context.experiment.cancellation_requested:
                with self.database.session() as session:
                    TaskQueue(session, keep_worker_lease=True).mark_cancelled(
                        self.worker_id, task_id
                    )
                return

            if context.task.inference_response_id is not None:
                with self.database.session() as session:
                    queue = TaskQueue(session, keep_worker_lease=True)
                    response_id = queue.resume_evaluation(self.worker_id, task_id)
                    response = session.get(InferenceResponse, response_id)
                    if response is None:
                        raise RuntimeError(
                            f"task {task_id} references missing inference response {response_id}"
                        )
                    response_content = cast(str, response.content)
            else:
                with self.database.session() as session:
                    TaskQueue(session, keep_worker_lease=True).mark_running(self.worker_id, task_id)
                request_id = str(uuid.uuid4())
                generation_config = {
                    **context.generation_config,
                    "seed": context.task.seed,
                }
                with self.database.session() as session:
                    TaskQueue(session, keep_worker_lease=True).persist_request(
                        self.worker_id,
                        task_id,
                        request_id=request_id,
                        model_id=context.task.model_id,
                        prompt=context.prompt,
                        generation_config=generation_config,
                    )
                provider = self._provider_for(context)
                result = provider.infer(
                    context.prompt,
                    chat_template_available=context.chat_template_available,
                    max_tokens=int(context.generation_config["max_tokens"]),
                    temperature=float(context.generation_config["temperature"]),
                    top_p=float(context.generation_config["top_p"]),
                    seed=context.task.seed,
                    request_id=request_id,
                )
                inference_completed = True
                heartbeat.check()
                runtime_version = provider.runtime_version()
                binary = (
                    provider.resolve_binary() if isinstance(provider, LlamaCppAdapter) else None
                )
                with self.database.session() as session:
                    TaskQueue(session, keep_worker_lease=True).persist_inference(
                        self.worker_id,
                        task_id,
                        result,
                        runtime_version=runtime_version,
                        cpu_fallback=None,
                        server_url=self.settings.llama_server_url,
                        binary_path=str(binary) if binary is not None else None,
                        gpu_layers=self.settings.gpu_layers,
                        context_size=context.context_size,
                        parallel_slots=self._execution_slots,
                        server_context_size=(
                            context.context_size * self._parallel_slots
                            if isinstance(provider, LlamaCppAdapter)
                            and provider.process is not None
                            else None
                        ),
                    )
                response_content = result.content

            heartbeat.check()
            evaluator_version = (
                EVALUATOR_VERSION if type(self.evaluator) is EvaluatorRegistry else None
            )
            with self.database.session() as session:
                TaskQueue(session, keep_worker_lease=True).record_evaluation_methodology(
                    self.worker_id, task_id, evaluator_version
                )
            evaluated = self.evaluator.evaluate(context.case, response_content)
            with self.database.session() as session:
                TaskQueue(session, keep_worker_lease=True).complete(
                    self.worker_id,
                    task_id,
                    evaluator=evaluated.evaluator,
                    evaluator_version=evaluator_version,
                    outcome=evaluated.outcome.value,
                    score=evaluated.score,
                    extracted_answer=evaluated.extracted_answer,
                    evidence=evaluated.evidence,
                    details=evaluated.details,
                )
        except WorkerLeaseLostError:
            raise
        except InferenceError as exc:
            self._record_task_failure(
                task_id,
                exc,
                request_id,
                context=context,
                record_runtime_error=not inference_completed,
            )
        except Exception as exc:
            self._record_task_failure(
                task_id,
                exc,
                request_id,
                context=context,
                record_runtime_error=not inference_completed,
            )
            raise
        finally:
            heartbeat.stop()

    def _record_task_failure(
        self,
        task_id: str,
        error: Exception,
        request_id: str | None,
        *,
        context: TaskContext | None,
        record_runtime_error: bool,
    ) -> None:
        with self.database.session() as session:
            queue = TaskQueue(session, keep_worker_lease=True)
            if request_id is not None and record_runtime_error:
                provider = self._provider
                runtime_version = provider.runtime_version() if provider is not None else None
                binary = (
                    provider.resolve_binary() if isinstance(provider, LlamaCppAdapter) else None
                )
                queue.record_inference_error(
                    self.worker_id,
                    task_id,
                    error,
                    runtime_version=runtime_version,
                    cpu_fallback=None,
                    server_url=self.settings.llama_server_url,
                    binary_path=str(binary) if binary is not None else None,
                    gpu_layers=self.settings.gpu_layers,
                    context_size=(
                        context.context_size if context is not None else self.settings.context_size
                    ),
                    parallel_slots=self._execution_slots,
                    server_context_size=(
                        context.context_size * self._parallel_slots
                        if context is not None
                        and isinstance(provider, LlamaCppAdapter)
                        and provider.process is not None
                        else None
                    ),
                )
            initial_backoff, max_backoff = self._retry_policy(task_id)
            queue.fail(
                self.worker_id,
                task_id,
                error,
                initial_backoff_seconds=initial_backoff,
                max_backoff_seconds=max_backoff,
            )

    def _load_context(self, task_id: str) -> TaskContext:
        with self.database.session() as session:
            task = session.get(ExecutionTaskRecord, task_id)
            if task is None:
                raise ValueError(f"unknown execution task ID: {task_id}")
            experiment = session.get(ExperimentRecord, task.experiment_id)
            if experiment is None:
                raise RuntimeError(f"task references missing experiment: {task.experiment_id}")
            model = session.get(ModelRecord, task.model_id)
            if model is None:
                raise RuntimeError(f"task references missing model: {task.model_id}")
            dataset_record = session.get(
                DatasetVersion,
                (task.dataset_id, task.dataset_version),
            )
            if dataset_record is None:
                raise RuntimeError(
                    f"task references missing dataset {task.dataset_id}@{task.dataset_version}"
                )
            variant = session.get(PromptVariantRecord, task.variant_id)
            if variant is None:
                raise RuntimeError(f"task references missing prompt variant: {task.variant_id}")
            dataset = DatasetSnapshot.model_validate(dataset_record.content, strict=False)
            if (
                dataset_record.fingerprint != experiment.dataset_fingerprint
                or dataset.fingerprint() != experiment.dataset_fingerprint
            ):
                raise RuntimeError("persisted dataset does not match the planned fingerprint")
            if experiment.model_snapshots.get(task.model_id) != task.model_fingerprint:
                raise RuntimeError("task model fingerprint does not match the experiment snapshot")
            cases = {case.case_id: case for case in dataset.cases}
            case = cases.get(task.case_id)
            if case is None:
                raise RuntimeError(f"task references missing dataset case: {task.case_id}")
            model_path = Path(cast(str, model.path)).expanduser().resolve(strict=True)
            specification = ExperimentSpecification.model_validate(experiment.specification)
            return TaskContext(
                task=task,
                experiment=experiment,
                model_path=model_path,
                model_fingerprint=task.model_fingerprint,
                chat_template_available=cast(bool, model.chat_template_available),
                case=case,
                prompt=variant.prompt,
                generation_config=task.generation_config,
                context_size=specification.context_size,
                request_timeout_seconds=specification.request_timeout_seconds,
            )

    def _provider_for(self, context: TaskContext) -> InferenceProvider:
        with self._provider_lock:
            return self._provider_for_locked(context)

    def _provider_for_locked(self, context: TaskContext) -> InferenceProvider:
        if (
            self._provider_slots == self._parallel_slots
            and self._provider_model_id == context.task.model_id
            and self._provider_model_fingerprint == context.model_fingerprint
            and self._provider is not None
        ):
            return self._provider
        self._close_provider()
        current_fingerprint = fingerprint(context.model_path, self.fingerprint_cache_dir)
        expected_fingerprint = f"sha256:{current_fingerprint}"
        if expected_fingerprint != context.model_fingerprint:
            raise RuntimeError(
                f"model {context.task.model_id} changed after experiment planning: "
                f"expected {context.model_fingerprint}, found {expected_fingerprint}"
            )
        provider = self.provider_factory(
            context.model_path,
            context.context_size,
            context.request_timeout_seconds,
        )
        try:
            provider.start(context.model_path)
        except Exception:
            provider.stop()
            raise
        self._provider = provider
        self._provider_slots = self._parallel_slots
        self._provider_model_id = context.task.model_id
        self._provider_model_fingerprint = context.model_fingerprint
        return provider

    def _llama_provider(
        self,
        _model_path: Path,
        context_size: int,
        request_timeout_seconds: float,
    ) -> InferenceProvider:
        return LlamaCppAdapter(
            self.settings.llama_server_url,
            self.settings.llama_server_binary,
            self.settings.llama_server_port,
            self.settings.gpu_layers,
            context_size,
            request_timeout_seconds,
            parallel_slots=self._parallel_slots,
        )

    def _close_provider(self) -> None:
        if self._provider is not None:
            self._provider.stop()
        self._provider = None
        self._provider_slots = None
        self._provider_model_id = None
        self._provider_model_fingerprint = None

    def _retry_policy(self, task_id: str) -> tuple[float, float]:
        with self.database.session() as session:
            task = session.get(ExecutionTaskRecord, task_id)
            if task is None:
                raise ValueError(f"unknown execution task ID: {task_id}")
            experiment = session.get(ExperimentRecord, task.experiment_id)
            if experiment is None:
                raise RuntimeError(f"missing experiment for task {task_id}")
            specification = ExperimentSpecification.model_validate(experiment.specification)
            policy = specification.retry_policy
            return (
                policy.initial_backoff_seconds,
                policy.max_backoff_seconds,
            )

    @staticmethod
    def _next_task_delay(session: Session, experiment_id: str) -> float:
        from sqlalchemy import func

        due_at = session.scalar(
            select(func.min(ExecutionTaskRecord.next_attempt_at)).where(
                ExecutionTaskRecord.experiment_id == experiment_id,
                ExecutionTaskRecord.state.in_(["pending", "retryable_failure"]),
            )
        )
        if due_at is None:
            return 0.05
        return max(0.0, float(due_at) - time.time())


class _Heartbeat:
    def __init__(
        self,
        database: Database,
        worker_id: str,
        task_id: str,
        lease_seconds: float,
    ) -> None:
        self.database = database
        self.worker_id = worker_id
        self.task_id = task_id
        self.lease_seconds = lease_seconds
        self._stop = threading.Event()
        self._errors: list[Exception] = []
        self._thread = threading.Thread(
            target=self._run,
            name=f"mindtrace-heartbeat-{task_id[:12]}",
            daemon=True,
        )
        self._thread.start()

    def check(self) -> None:
        if self._errors:
            raise WorkerLeaseLostError(
                f"worker heartbeat failed for task {self.task_id}: {self._errors[0]}"
            ) from self._errors[0]

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            raise WorkerLeaseLostError(f"worker heartbeat did not stop for task {self.task_id}")

    def _run(self) -> None:
        interval = max(0.1, min(self.lease_seconds / 3, 10.0))
        while not self._stop.wait(interval):
            try:
                with self.database.session() as session:
                    TaskQueue(session).heartbeat(
                        self.worker_id,
                        self.task_id,
                        lease_seconds=self.lease_seconds,
                    )
            except Exception as exc:
                self._errors.append(exc)
                self._stop.set()
                return
