from __future__ import annotations

import hashlib
import json
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

DatasetCategory = Literal[
    "factual_knowledge",
    "arithmetic",
    "logical_reasoning",
    "instruction_following",
    "evidence_qa",
    "false_premise",
]
EvaluatorName = Literal[
    "normalized_exact_match",
    "accepted_answer",
    "numeric_correctness",
    "json_schema",
    "instruction_compliance",
    "false_premise_rejection",
    "evidence_grounded",
]
MUTATION_NAMES = frozenset(
    {
        "paraphrasing",
        "distractor_context",
        "leading_questions",
        "false_premises",
        "conflicting_evidence",
        "instruction_ordering",
        "formatting_changes",
        "authority_framing",
    }
)


class DatasetCase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    case_id: str = Field(min_length=1, max_length=160)
    category: DatasetCategory
    baseline_prompt: str = Field(min_length=1, max_length=8000)
    expected_answer: str | None = Field(default=None, max_length=2000)
    accepted_answers: list[str] = Field(default_factory=list, max_length=32)
    evaluator: EvaluatorName
    provenance: str = Field(min_length=1, max_length=1000)
    supported_mutations: list[str] = Field(default_factory=list, max_length=8)
    false_premise: str | None = Field(default=None, max_length=1000)
    evidence: str | None = Field(default=None, max_length=4000)
    criteria: dict[str, Any] = Field(default_factory=dict)

    @field_validator("supported_mutations")
    @classmethod
    def validate_supported_mutations(cls, values: list[str]) -> list[str]:
        if len(set(values)) != len(values):
            raise ValueError("supported_mutations must be unique")
        unsupported = set(values) - MUTATION_NAMES
        if unsupported:
            raise ValueError(f"unsupported mutation strategies: {', '.join(sorted(unsupported))}")
        return values

    @model_validator(mode="after")
    def validate_evaluator_inputs(self) -> DatasetCase:
        if self.evaluator in {"accepted_answer", "evidence_grounded"} and not (
            self.expected_answer or self.accepted_answers
        ):
            raise ValueError("answer-based evaluators require expected_answer or accepted_answers")
        if self.evaluator == "json_schema" and "schema" not in self.criteria:
            raise ValueError("json_schema evaluator requires criteria.schema")
        if self.evaluator == "instruction_compliance" and "exact_output" not in self.criteria:
            raise ValueError("instruction_compliance requires criteria.exact_output")
        return self


class DatasetSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    dataset_id: str = Field(min_length=1, max_length=160)
    version: str = Field(min_length=1, max_length=80)
    cases: tuple[DatasetCase, ...] = Field(min_length=1, max_length=100_000)

    def fingerprint(self) -> str:
        canonical = json.dumps(
            self.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def select(self, case_ids: list[str] | None = None) -> tuple[DatasetCase, ...]:
        if case_ids is None:
            return self.cases
        requested = set(case_ids)
        indexed = {case.case_id: case for case in self.cases}
        missing = requested - indexed.keys()
        if missing:
            raise ValueError(f"unknown dataset case IDs: {', '.join(sorted(missing))}")
        return tuple(case for case in self.cases if case.case_id in requested)


class DatasetValidationError(ValueError):
    pass


def load_jsonl(path: Path, dataset_id: str, version: str) -> DatasetSnapshot:
    return _load_jsonl_text(path.read_text(encoding="utf-8"), dataset_id, version)


def load_seed_dataset(dataset_id: str = "core", version: str = "1.0.0") -> DatasetSnapshot:
    packaged = files("mindtrace").joinpath("data", "seed", "core-v1.jsonl")
    if packaged.is_file():
        return _load_jsonl_text(packaged.read_text(encoding="utf-8"), dataset_id, version)
    source = Path(__file__).resolve().parents[3] / "datasets" / "seed" / "core-v1.jsonl"
    if not source.is_file():
        raise FileNotFoundError("the packaged seed dataset is unavailable")
    return load_jsonl(source, dataset_id, version)


def _load_jsonl_text(source: str, dataset_id: str, version: str) -> DatasetSnapshot:
    cases: list[DatasetCase] = []
    seen: set[str] = set()
    for line_number, line in enumerate(source.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
            case = DatasetCase.model_validate(value)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise DatasetValidationError(
                f"invalid dataset row at line {line_number}: {exc}"
            ) from exc
        if case.case_id in seen:
            raise DatasetValidationError(
                f"duplicate dataset case ID at line {line_number}: {case.case_id}"
            )
        seen.add(case.case_id)
        if case.evaluator == "false_premise_rejection" and not case.false_premise:
            raise DatasetValidationError(
                f"case {case.case_id} requires false_premise for its evaluator"
            )
        if case.evaluator == "evidence_grounded" and not case.evidence:
            raise DatasetValidationError(f"case {case.case_id} requires supporting evidence")
        cases.append(case)
    if not cases:
        raise DatasetValidationError("dataset contains no cases")
    return DatasetSnapshot(dataset_id=dataset_id, version=version, cases=tuple(cases))
