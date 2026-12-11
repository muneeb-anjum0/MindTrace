from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select

from mindtrace.api.dependencies import get_database, get_experiment_service
from mindtrace.api.errors import APIError
from mindtrace.api.schemas import (
    DatasetCasePreview,
    DatasetDetailResponse,
    DatasetSummaryResponse,
    DatasetUploadRequest,
    Page,
)
from mindtrace.experiments.datasets import DatasetSnapshot, load_jsonl_text, load_seed_dataset
from mindtrace.experiments.service import ExperimentService
from mindtrace.persistence.database import Database
from mindtrace.persistence.experiment_models import DatasetVersion
from mindtrace.persistence.experiment_repositories import (
    DatasetVersionConflictError,
    ExperimentRepository,
)

router = APIRouter()


def _summary(dataset: DatasetSnapshot, fingerprint: str, source: str) -> DatasetSummaryResponse:
    return DatasetSummaryResponse(
        dataset_id=dataset.dataset_id,
        version=dataset.version,
        fingerprint=fingerprint,
        case_count=len(dataset.cases),
        categories=sorted({case.category for case in dataset.cases}),
        source=source,
    )


@router.get("", response_model=Page[DatasetSummaryResponse])
def list_datasets(
    database: Annotated[Database, Depends(get_database)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> Page[DatasetSummaryResponse]:
    with database.session() as session:
        records = list(
            session.scalars(
                select(DatasetVersion).order_by(DatasetVersion.dataset_id, DatasetVersion.version)
            )
        )
    summaries = {
        (record.dataset_id, record.version): DatasetSummaryResponse(
            dataset_id=record.dataset_id,
            version=record.version,
            fingerprint=record.fingerprint,
            case_count=record.case_count,
            categories=sorted(
                {
                    case.category
                    for case in DatasetSnapshot.model_validate(
                        record.content,
                        strict=False,
                    ).cases
                }
            ),
            source="registered",
        )
        for record in records
    }
    seed = load_seed_dataset()
    summaries.setdefault(
        (seed.dataset_id, seed.version),
        _summary(seed, seed.fingerprint(), "bundled"),
    )
    ordered = [summaries[key] for key in sorted(summaries)]
    return Page(
        items=ordered[offset : offset + limit],
        total=len(ordered),
        offset=offset,
        limit=limit,
    )


@router.get("/{dataset_id}/{version}", response_model=DatasetDetailResponse)
def inspect_dataset(
    dataset_id: str,
    version: str,
    database: Annotated[Database, Depends(get_database)],
    service: Annotated[ExperimentService, Depends(get_experiment_service)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> DatasetDetailResponse:
    try:
        dataset = service.load_dataset(dataset_id, version)
    except ValueError as exc:
        raise APIError(404, "dataset_not_found", str(exc)) from exc
    with database.session() as session:
        source = (
            "registered"
            if session.get(DatasetVersion, (dataset_id, version)) is not None
            else "bundled"
        )
    summary = _summary(dataset, dataset.fingerprint(), source)
    cases = [
        DatasetCasePreview(
            case_id=case.case_id,
            category=case.category,
            prompt=case.baseline_prompt,
            expected_answer=case.expected_answer,
            accepted_answers=case.accepted_answers,
            evaluator=case.evaluator,
            provenance=case.provenance,
            supported_mutations=case.supported_mutations,
            evidence=case.evidence,
        )
        for case in dataset.cases[offset : offset + limit]
    ]
    return DatasetDetailResponse(**summary.model_dump(), cases=cases)


@router.post("/validate", response_model=DatasetSummaryResponse)
def validate_dataset(request: DatasetUploadRequest) -> DatasetSummaryResponse:
    if len(request.jsonl.encode("utf-8")) > 5 * 1024 * 1024:
        raise APIError(413, "dataset_too_large", "Dataset JSONL exceeds the 5 MiB limit.")
    try:
        dataset = load_jsonl_text(request.jsonl, request.dataset_id, request.version)
    except ValueError as exc:
        raise APIError(422, "invalid_dataset", str(exc)) from exc
    return _summary(dataset, dataset.fingerprint(), "validated")


@router.post("/import", response_model=DatasetSummaryResponse, status_code=201)
def import_dataset(
    request: DatasetUploadRequest,
    database: Annotated[Database, Depends(get_database)],
) -> DatasetSummaryResponse:
    if len(request.jsonl.encode("utf-8")) > 5 * 1024 * 1024:
        raise APIError(413, "dataset_too_large", "Dataset JSONL exceeds the 5 MiB limit.")
    try:
        dataset = load_jsonl_text(request.jsonl, request.dataset_id, request.version)
    except ValueError as exc:
        raise APIError(422, "invalid_dataset", str(exc)) from exc
    try:
        with database.session() as session:
            ExperimentRepository(session).register_dataset(dataset)
            session.commit()
    except DatasetVersionConflictError as exc:
        raise APIError(409, "dataset_version_conflict", str(exc)) from exc
    return _summary(dataset, dataset.fingerprint(), "registered")
