from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from mindtrace.experiments.specification import ExperimentSpecification


class APIRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Page[T](BaseModel):
    items: list[T]
    total: int
    offset: int
    limit: int


class ErrorDetail(BaseModel):
    location: str | None = None
    message: str
    type: str | None = None


class ErrorEnvelope(BaseModel):
    code: str
    message: str
    request_id: str
    details: Any | None = None


class ErrorResponse(BaseModel):
    error: ErrorEnvelope


class HealthResponse(BaseModel):
    application: str
    runtime_available: bool | None


class SystemStatusResponse(BaseModel):
    version: str
    database: str
    migration_revision: str | None
    runtime_available: bool
    runtime_version: str | None
    worker_active: bool
    worker_heartbeat_at: str | None
    cpu: str | None
    gpu: str | None
    gpu_memory: str | None
    gpu_driver: str | None


class ModelDiscoveryRequest(APIRequest):
    directories: list[str] = Field(min_length=1, max_length=16)


class ModelResponse(BaseModel):
    id: str
    filename: str
    file_size: int
    architecture: str | None
    quantization: str | None
    parameter_count: str | None
    context_length: int | None
    chat_template_available: bool
    compatibility: str
    fingerprint: str
    discovered_at: str


class ModelValidationResponse(BaseModel):
    model_id: str
    runtime_identity_verified: bool
    runtime_version: str | None
    gpu_layers: int
    context_size: int


class DatasetSummaryResponse(BaseModel):
    dataset_id: str
    version: str
    fingerprint: str
    case_count: int
    categories: list[str]
    source: str


class DatasetUploadRequest(APIRequest):
    dataset_id: str = Field(min_length=1, max_length=160)
    version: str = Field(min_length=1, max_length=80)
    jsonl: str = Field(min_length=1)


class ExperimentPlanRequest(APIRequest):
    specification: ExperimentSpecification
    approve_over_budget: bool = False


class ExperimentCreateRequest(ExperimentPlanRequest):
    pass


class ExperimentResponse(BaseModel):
    experiment_id: str
    name: str
    state: str
    planned_tasks: int
    task_states: dict[str, int]
    progress: float
    created_at: str
    started_at: str | None
    completed_at: str | None
    deleted_at: str | None = None
    parallel_limit: int | None = None
    scheduling_reason: str | None = None


class ExperimentSubmissionResponse(BaseModel):
    experiment_id: str
    state: str
    created: bool
    plan: dict[str, Any]


class LifecycleResponse(BaseModel):
    experiment_id: str
    action: str
    state: str
    note: str | None = None


class TaskResponse(BaseModel):
    task_id: str
    ordinal: int
    model_id: str
    case_id: str
    category: str
    strategy: str
    repetition: int
    seed: int
    state: str
    attempt_count: int
    max_attempts: int
    outcome: str | None
    error_class: str | None
    error_message: str | None
    original_prompt: str
    executed_prompt: str
    expected_answer: str | None
    accepted_answers: list[str]
    response: str | None
    extracted_answer: str | None
    evidence: list[str]
    details: dict[str, Any]
    generation_config: dict[str, int | float]
    duration_seconds: float | None
    throughput_tokens_per_second: float | None


class DatasetCasePreview(BaseModel):
    case_id: str
    category: str
    prompt: str
    expected_answer: str | None
    accepted_answers: list[str]
    evaluator: str
    provenance: str
    supported_mutations: list[str]
    evidence: str | None


class DatasetDetailResponse(DatasetSummaryResponse):
    cases: list[DatasetCasePreview]
