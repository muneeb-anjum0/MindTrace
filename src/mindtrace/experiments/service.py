from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from mindtrace.experiments.datasets import (
    DatasetSnapshot,
    load_jsonl,
    load_seed_dataset,
)
from mindtrace.experiments.mutations import MUTATION_ENGINE_VERSION
from mindtrace.experiments.planner import ExperimentPlan, plan_experiment
from mindtrace.experiments.specification import ExperimentSpecification
from mindtrace.inference.discovery import fingerprint
from mindtrace.persistence.database import (
    Database,
    InferenceRequest,
    InferenceResponse,
    ModelRecord,
)
from mindtrace.persistence.experiment_models import (
    ApiIdempotencyRecord,
    DatasetVersion,
    ExperimentRecord,
)
from mindtrace.persistence.experiment_repositories import (
    ExperimentRepository,
    MethodologyIncompatibleError,
)


@dataclass(frozen=True)
class ModelSnapshot:
    model_id: str
    filename: str
    path: Path
    fingerprint: str
    chat_template_available: bool


@dataclass(frozen=True)
class PreparedExperiment:
    specification: ExperimentSpecification
    dataset: DatasetSnapshot
    plan: ExperimentPlan
    models: dict[str, ModelSnapshot]


class IdempotencyConflictError(ValueError):
    pass


class ExperimentService:
    def __init__(
        self,
        database: Database,
        *,
        fingerprint_cache_dir: Path = Path("data/cache"),
    ) -> None:
        self.database = database
        self.fingerprint_cache_dir = fingerprint_cache_dir

    def prepare(
        self,
        specification: ExperimentSpecification,
        *,
        allow_over_budget: bool = False,
    ) -> PreparedExperiment:
        dataset = self.load_dataset(
            specification.dataset_id,
            specification.dataset_version,
        )
        models = self.load_models(specification.model_ids)
        measured_mean = self._historical_mean_duration(specification.model_ids)
        plan = plan_experiment(
            specification,
            dataset,
            {model_id: model.fingerprint for model_id, model in models.items()},
            allow_over_budget=allow_over_budget,
            estimated_seconds_per_inference=measured_mean,
        )
        return PreparedExperiment(specification, dataset, plan, models)

    def create(
        self,
        prepared: PreparedExperiment,
        *,
        over_budget_approved: bool = False,
    ) -> str:
        with self.database.session() as session:
            experiment_id = ExperimentRepository(session).create(
                prepared.specification,
                prepared.dataset,
                prepared.plan,
                over_budget_approved=over_budget_approved,
            )
            session.commit()
        return experiment_id

    def submit(
        self,
        prepared: PreparedExperiment,
        idempotency_key: str,
        *,
        over_budget_approved: bool = False,
    ) -> tuple[str, bool]:
        if not idempotency_key or len(idempotency_key) > 128:
            raise ValueError("idempotency key must contain between 1 and 128 characters")
        request_fingerprint = self._request_fingerprint(
            prepared.specification,
            prepared.plan.dataset_fingerprint,
            {model_id: model.fingerprint for model_id, model in prepared.models.items()},
            over_budget_approved,
        )

        with self.database.session() as session:
            existing = session.get(ApiIdempotencyRecord, idempotency_key)
            if existing is not None:
                return self._idempotent_result(existing, request_fingerprint)

            repository = ExperimentRepository(session)
            experiment_id = repository.create(
                prepared.specification,
                prepared.dataset,
                prepared.plan,
                over_budget_approved=over_budget_approved,
            )
            repository.queue(experiment_id)
            session.add(
                ApiIdempotencyRecord(
                    key=idempotency_key,
                    request_fingerprint=request_fingerprint,
                    experiment_id=experiment_id,
                    created_at=self.database.utcnow(),
                )
            )
            try:
                session.commit()
            except IntegrityError:
                session.rollback()
                existing = session.get(ApiIdempotencyRecord, idempotency_key)
                if existing is None:
                    raise
                return self._idempotent_result(existing, request_fingerprint)
        return experiment_id, True

    def lookup_submission(
        self,
        idempotency_key: str,
        specification: ExperimentSpecification,
        *,
        over_budget_approved: bool,
    ) -> tuple[str, str, PreparedExperiment] | None:
        if not idempotency_key or len(idempotency_key) > 128:
            raise ValueError("idempotency key must contain between 1 and 128 characters")
        requested_specification = specification.model_dump(mode="json")
        with self.database.session() as session:
            existing = session.get(ApiIdempotencyRecord, idempotency_key)
            if existing is None:
                return None
            experiment = session.get(ExperimentRecord, existing.experiment_id)
            if experiment is None:
                raise RuntimeError("idempotency record references a missing experiment")
            if experiment.mutation_engine_version != MUTATION_ENGINE_VERSION:
                raise MethodologyIncompatibleError(
                    "Cannot reconstruct the original plan with the current mutation methodology"
                )
            if experiment.specification != requested_specification:
                raise IdempotencyConflictError(
                    "Idempotency-Key was already used with a different experiment request"
                )
            effective_approval = bool(experiment.over_budget_approved and over_budget_approved)
            expected_fingerprint = self._request_fingerprint(
                specification,
                experiment.dataset_fingerprint,
                experiment.model_snapshots,
                effective_approval,
            )
            self._idempotent_result(existing, expected_fingerprint)

            dataset_record = session.get(
                DatasetVersion,
                (experiment.dataset_id, experiment.dataset_version),
            )
            if (
                dataset_record is None
                or dataset_record.fingerprint != experiment.dataset_fingerprint
            ):
                raise RuntimeError("idempotent experiment dataset snapshot is unavailable")
            dataset = DatasetSnapshot.model_validate(dataset_record.content, strict=False)
            if dataset.fingerprint() != experiment.dataset_fingerprint:
                raise RuntimeError("idempotent experiment dataset fingerprint is invalid")

            if set(experiment.model_snapshots) != set(specification.model_ids):
                raise RuntimeError("idempotent experiment model snapshots are incomplete")
            models: dict[str, ModelSnapshot] = {}
            for model_id in specification.model_ids:
                record = session.get(ModelRecord, model_id)
                if record is None:
                    raise RuntimeError(f"idempotent experiment model is unavailable: {model_id}")
                models[model_id] = ModelSnapshot(
                    model_id=model_id,
                    filename=cast(str, record.filename),
                    path=Path(cast(str, record.path)),
                    fingerprint=experiment.model_snapshots[model_id],
                    chat_template_available=cast(bool, record.chat_template_available),
                )

            plan = plan_experiment(
                specification,
                dataset,
                experiment.model_snapshots,
                allow_over_budget=True,
            )
            plan = replace(
                plan,
                estimated_runtime_seconds=experiment.estimated_runtime_seconds,
                runtime_estimate_source=experiment.runtime_estimate_source,
            )
            prepared = PreparedExperiment(specification, dataset, plan, models)
            return experiment.id, experiment.state, prepared

    def import_dataset(self, path: Path, dataset_id: str, version: str) -> DatasetSnapshot:
        dataset = load_jsonl(path, dataset_id=dataset_id, version=version)
        with self.database.session() as session:
            ExperimentRepository(session).register_dataset(dataset)
            session.commit()
        return dataset

    def load_dataset(self, dataset_id: str, version: str) -> DatasetSnapshot:
        with self.database.session() as session:
            stored = session.get(DatasetVersion, (dataset_id, version))
            if stored is not None:
                dataset = DatasetSnapshot.model_validate(stored.content, strict=False)
                if dataset.fingerprint() != stored.fingerprint:
                    raise ValueError(
                        f"stored dataset {dataset_id}@{version} failed its fingerprint check"
                    )
                return dataset
        if dataset_id == "core" and version == "1.0.0":
            return load_seed_dataset(dataset_id, version)
        raise ValueError(
            f"dataset {dataset_id}@{version} is not registered; import its JSONL snapshot first"
        )

    def load_models(self, model_ids: list[str]) -> dict[str, ModelSnapshot]:
        snapshots: dict[str, ModelSnapshot] = {}
        with self.database.session() as session:
            for model_id in model_ids:
                record = session.get(ModelRecord, model_id)
                if record is None:
                    raise ValueError(f"unknown model ID: {model_id}")
                if cast(bool, record.is_multimodal_projector):
                    raise ValueError(f"model {model_id} is a multimodal projector")
                path = Path(cast(str, record.path)).expanduser().resolve(strict=True)
                if not path.is_file():
                    raise ValueError(f"model path is not a file: {path}")
                actual_hash = fingerprint(path, self.fingerprint_cache_dir)
                actual_fingerprint = f"sha256:{actual_hash}"
                stored_fingerprint = cast(str, record.fingerprint)
                if stored_fingerprint != actual_fingerprint:
                    raise ValueError(
                        f"model {model_id} changed since discovery: "
                        f"stored {stored_fingerprint}, found {actual_fingerprint}"
                    )
                snapshots[model_id] = ModelSnapshot(
                    model_id=model_id,
                    filename=cast(str, record.filename),
                    path=path,
                    fingerprint=actual_fingerprint,
                    chat_template_available=cast(bool, record.chat_template_available),
                )
        return snapshots

    def _historical_mean_duration(self, model_ids: list[str]) -> float | None:
        with self.database.session() as session:
            value = session.scalar(
                select(func.avg(InferenceResponse.duration_seconds))
                .join(
                    InferenceRequest,
                    InferenceRequest.id == InferenceResponse.request_id,
                )
                .where(
                    InferenceRequest.model_id.in_(model_ids),
                    InferenceResponse.duration_seconds.is_not(None),
                )
            )
        if value is None:
            return None
        measured = float(value)
        return measured if measured > 0 else None

    @staticmethod
    def _idempotent_result(
        existing: ApiIdempotencyRecord,
        request_fingerprint: str,
    ) -> tuple[str, bool]:
        if existing.request_fingerprint != request_fingerprint:
            raise IdempotencyConflictError(
                "Idempotency-Key was already used with a different experiment request"
            )
        return existing.experiment_id, False

    @staticmethod
    def _request_fingerprint(
        specification: ExperimentSpecification,
        dataset_fingerprint: str,
        model_fingerprints: dict[str, str],
        over_budget_approved: bool,
    ) -> str:
        request_payload = {
            "specification": specification.model_dump(mode="json"),
            "dataset_fingerprint": dataset_fingerprint,
            "model_fingerprints": model_fingerprints,
            "over_budget_approved": over_budget_approved,
        }
        return hashlib.sha256(
            json.dumps(
                request_payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
