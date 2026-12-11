from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

from sqlalchemy import func, select

from mindtrace.experiments.datasets import (
    DatasetSnapshot,
    load_jsonl,
    load_seed_dataset,
)
from mindtrace.experiments.planner import ExperimentPlan, plan_experiment
from mindtrace.experiments.specification import ExperimentSpecification
from mindtrace.inference.discovery import fingerprint
from mindtrace.persistence.database import (
    Database,
    InferenceRequest,
    InferenceResponse,
    ModelRecord,
)
from mindtrace.persistence.experiment_models import DatasetVersion
from mindtrace.persistence.experiment_repositories import ExperimentRepository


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
