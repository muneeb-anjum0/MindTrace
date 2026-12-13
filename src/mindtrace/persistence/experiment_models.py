from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from mindtrace.persistence.database import Base


class DatasetVersion(Base):
    __tablename__ = "dataset_versions"

    dataset_id: Mapped[str] = mapped_column(String, primary_key=True)
    version: Mapped[str] = mapped_column(String, primary_key=True)
    fingerprint: Mapped[str] = mapped_column(String, nullable=False)
    case_count: Mapped[int] = mapped_column(nullable=False)
    content: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ExperimentRecord(Base):
    __tablename__ = "experiments"
    __table_args__ = (
        ForeignKeyConstraint(
            ["dataset_id", "dataset_version"],
            ["dataset_versions.dataset_id", "dataset_versions.version"],
            name="fk_experiments_dataset_version",
        ),
        CheckConstraint(
            "state IN ('created', 'validated', 'queued', 'running', 'pausing', 'paused', "
            "'cancelling', 'cancelled', 'completed', 'completed_with_errors', 'failed')",
            name="ck_experiments_state",
        ),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    specification: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False)
    specification_fingerprint: Mapped[str] = mapped_column(String, nullable=False)
    dataset_id: Mapped[str] = mapped_column(String, nullable=False)
    dataset_version: Mapped[str] = mapped_column(String, nullable=False)
    dataset_fingerprint: Mapped[str] = mapped_column(String, nullable=False)
    model_snapshots: Mapped[dict[str, str]] = mapped_column(JSON, nullable=False)
    mutation_engine_version: Mapped[str | None] = mapped_column(String)
    evaluator_version: Mapped[str | None] = mapped_column(String)
    root_seed: Mapped[int] = mapped_column(nullable=False)
    state: Mapped[str] = mapped_column(String, nullable=False)
    execution_time_budget_seconds: Mapped[float | None] = mapped_column(Float)
    estimated_runtime_seconds: Mapped[float | None] = mapped_column(Float)
    runtime_estimate_source: Mapped[str | None] = mapped_column(String)
    over_budget_approved: Mapped[bool] = mapped_column(default=False, nullable=False)
    cancellation_requested: Mapped[bool] = mapped_column(default=False, nullable=False)
    pause_requested: Mapped[bool] = mapped_column(default=False, nullable=False)
    failure_summary: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class PromptVariantRecord(Base):
    __tablename__ = "prompt_variants"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    case_id: Mapped[str] = mapped_column(String, nullable=False)
    strategy: Mapped[str] = mapped_column(String, nullable=False)
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    seed: Mapped[int] = mapped_column(nullable=False)
    parameters: Mapped[dict[str, str | int | float | bool]] = mapped_column(JSON, nullable=False)
    meaning_preserving: Mapped[bool] = mapped_column(nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ExecutionTaskRecord(Base):
    __tablename__ = "execution_tasks"
    __table_args__ = (
        ForeignKeyConstraint(
            ["dataset_id", "dataset_version"],
            ["dataset_versions.dataset_id", "dataset_versions.version"],
            name="fk_execution_tasks_dataset_version",
        ),
        CheckConstraint(
            "state IN ('pending', 'claimed', 'running', 'evaluating', 'succeeded', "
            "'retryable_failure', 'permanent_failure', 'cancelled')",
            name="ck_execution_tasks_state",
        ),
        UniqueConstraint(
            "experiment_id",
            "model_id",
            "case_id",
            "variant_id",
            "generation_fingerprint",
            "repetition",
            name="uq_execution_task_identity",
        ),
        Index("ix_execution_tasks_experiment_state_ordinal", "experiment_id", "state", "ordinal"),
        Index("ix_execution_tasks_claim", "state", "next_attempt_at", "ordinal"),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id"), nullable=False)
    ordinal: Mapped[int] = mapped_column(nullable=False)
    model_id: Mapped[str] = mapped_column(ForeignKey("models.id"), nullable=False)
    model_fingerprint: Mapped[str] = mapped_column(String, nullable=False)
    dataset_id: Mapped[str] = mapped_column(String, nullable=False)
    dataset_version: Mapped[str] = mapped_column(String, nullable=False)
    case_id: Mapped[str] = mapped_column(String, nullable=False)
    variant_id: Mapped[str] = mapped_column(ForeignKey("prompt_variants.id"), nullable=False)
    generation_config: Mapped[dict[str, int | float]] = mapped_column(JSON, nullable=False)
    generation_fingerprint: Mapped[str] = mapped_column(String, nullable=False)
    repetition: Mapped[int] = mapped_column(nullable=False)
    seed: Mapped[int] = mapped_column(nullable=False)
    evaluator: Mapped[str] = mapped_column(String, nullable=False)
    state: Mapped[str] = mapped_column(String, nullable=False)
    attempt_count: Mapped[int] = mapped_column(default=0, nullable=False)
    max_attempts: Mapped[int] = mapped_column(nullable=False)
    worker_id: Mapped[str | None] = mapped_column(String)
    lease_expires_at: Mapped[float | None] = mapped_column(Float)
    next_attempt_at: Mapped[float] = mapped_column(Float, nullable=False)
    inference_response_id: Mapped[int | None] = mapped_column(ForeignKey("inference_responses.id"))
    error_class: Mapped[str | None] = mapped_column(String)
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ExecutionAttemptRecord(Base):
    __tablename__ = "execution_attempts"
    __table_args__ = (
        UniqueConstraint("task_id", "attempt_number", name="uq_execution_attempt_number"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    task_id: Mapped[str] = mapped_column(ForeignKey("execution_tasks.id"), nullable=False)
    attempt_number: Mapped[int] = mapped_column(nullable=False)
    owner_id: Mapped[str | None] = mapped_column(String)
    evaluator_version: Mapped[str | None] = mapped_column(String)
    state: Mapped[str] = mapped_column(String, nullable=False)
    request_id: Mapped[str | None] = mapped_column(ForeignKey("inference_requests.id"))
    error_class: Mapped[str | None] = mapped_column(String)
    error_message: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class EvaluationResultRecord(Base):
    __tablename__ = "evaluation_results"
    __table_args__ = (
        CheckConstraint(
            "outcome IN ('correct', 'incorrect', 'ambiguous', 'unparseable', 'unsupported')",
            name="ck_evaluation_results_outcome",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    task_id: Mapped[str] = mapped_column(
        ForeignKey("execution_tasks.id"), nullable=False, unique=True
    )
    evaluator: Mapped[str] = mapped_column(String, nullable=False)
    evaluator_version: Mapped[str | None] = mapped_column(String)
    outcome: Mapped[str] = mapped_column(String, nullable=False)
    score: Mapped[float | None] = mapped_column(Float)
    extracted_answer: Mapped[str | None] = mapped_column(Text)
    evidence: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    details: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False)
    response_id: Mapped[int] = mapped_column(ForeignKey("inference_responses.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ExperimentEventRecord(Base):
    __tablename__ = "experiment_events"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id"), nullable=False)
    event_type: Mapped[str] = mapped_column(String, nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ExperimentManifestRecord(Base):
    __tablename__ = "experiment_manifests"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.id"), nullable=False, unique=True
    )
    schema_version: Mapped[int] = mapped_column(nullable=False)
    fingerprint: Mapped[str] = mapped_column(String, nullable=False)
    manifest: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ApiIdempotencyRecord(Base):
    __tablename__ = "api_idempotency_records"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    request_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.id"),
        nullable=False,
        unique=True,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class WorkerLeaseRecord(Base):
    __tablename__ = "worker_leases"
    __table_args__ = (CheckConstraint("id = 1", name="ck_worker_lease_singleton"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    owner_id: Mapped[str | None] = mapped_column(String)
    expires_at: Mapped[float | None] = mapped_column(Float)
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
