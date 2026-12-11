from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, InvalidOperation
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


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def _parse_finite_json_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"non-finite JSON number: {value}")
    return parsed


def _validate_json_schema_definition(schema: dict[str, Any], path: str = "$") -> None:
    supported_keywords = {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "const",
        "items",
        "enum",
    }
    unsupported = set(schema) - supported_keywords
    if unsupported:
        raise ValueError(
            f"{path} uses unsupported JSON schema keywords: {', '.join(sorted(unsupported))}"
        )
    schema_type = schema.get("type")
    supported_types = {"object", "array", "string", "integer", "number", "boolean", "null"}
    if schema_type is not None and (
        not isinstance(schema_type, str) or schema_type not in supported_types
    ):
        raise ValueError(f"{path} has unsupported JSON schema type: {schema_type}")
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        raise ValueError(f"{path}.enum must be a non-empty array")
    if schema_type == "object":
        if "items" in schema:
            raise ValueError(f"{path} object schema cannot declare items")
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if not isinstance(properties, dict) or not isinstance(required, list):
            raise ValueError(f"{path} object properties/required have invalid shapes")
        if any(not isinstance(key, str) for key in required):
            raise ValueError(f"{path}.required entries must be strings")
        if len(set(required)) != len(required):
            raise ValueError(f"{path}.required entries must be unique")
        additional_properties = schema.get("additionalProperties", True)
        if not isinstance(additional_properties, bool):
            raise ValueError(f"{path}.additionalProperties must be a boolean")
        for key, property_schema in properties.items():
            if not isinstance(key, str) or not isinstance(property_schema, dict):
                raise ValueError(f"{path}.properties must map string names to schema objects")
            _validate_json_schema_definition(property_schema, f"{path}.{key}")
    elif schema_type == "array":
        if set(schema) & {"properties", "required", "additionalProperties"}:
            raise ValueError(f"{path} array schema has object-only keywords")
        item_schema = schema.get("items")
        if item_schema is not None:
            if not isinstance(item_schema, dict):
                raise ValueError(f"{path}.items must be a schema object")
            _validate_json_schema_definition(item_schema, f"{path}[]")
    elif set(schema) - {"type", "const", "enum"}:
        raise ValueError(f"{path} has keywords unsupported for schema type {schema_type!r}")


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

    @field_validator("expected_answer")
    @classmethod
    def validate_expected_answer(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("expected_answer cannot be blank")
        return value

    @field_validator("accepted_answers")
    @classmethod
    def validate_accepted_answers(cls, values: list[str]) -> list[str]:
        if any(not value.strip() for value in values):
            raise ValueError("accepted_answers cannot contain blank values")
        return values

    @model_validator(mode="after")
    def validate_evaluator_inputs(self) -> DatasetCase:
        allowed_criteria = {
            "numeric_correctness": {"tolerance"},
            "json_schema": {"schema"},
            "instruction_compliance": {"exact_output"},
        }.get(self.evaluator, set())
        unsupported_criteria = set(self.criteria) - allowed_criteria
        if unsupported_criteria:
            raise ValueError(
                f"unsupported criteria for {self.evaluator}: "
                f"{', '.join(sorted(unsupported_criteria))}"
            )
        if self.evaluator in {"accepted_answer", "evidence_grounded"} and not (
            self.expected_answer or self.accepted_answers
        ):
            raise ValueError("answer-based evaluators require expected_answer or accepted_answers")
        if self.evaluator == "normalized_exact_match" and self.expected_answer is None:
            raise ValueError("normalized_exact_match requires expected_answer")
        if self.evaluator == "numeric_correctness":
            if self.expected_answer is None:
                raise ValueError("numeric_correctness requires expected_answer")
            try:
                expected = Decimal(self.expected_answer.replace(",", "").strip())
            except InvalidOperation as exc:
                raise ValueError("numeric expected_answer must be a finite number") from exc
            if not expected.is_finite():
                raise ValueError("numeric expected_answer must be a finite number")
            tolerance = self.criteria.get("tolerance", 0)
            if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
                raise ValueError("numeric tolerance must be a finite non-negative number")
            try:
                decimal_tolerance = Decimal(str(tolerance))
            except InvalidOperation as exc:
                raise ValueError("numeric tolerance must be a finite non-negative number") from exc
            if not decimal_tolerance.is_finite() or decimal_tolerance < 0:
                raise ValueError("numeric tolerance must be a finite non-negative number")
        if self.evaluator == "json_schema":
            schema = self.criteria.get("schema")
            if not isinstance(schema, dict):
                raise ValueError("json_schema evaluator requires an object criteria.schema")
            _validate_json_schema_definition(schema)
        if self.evaluator == "instruction_compliance" and not isinstance(
            self.criteria.get("exact_output"), str
        ):
            raise ValueError("instruction_compliance requires string criteria.exact_output")
        if self.evaluator == "false_premise_rejection" and not (
            self.false_premise and self.false_premise.strip()
        ):
            raise ValueError("false_premise_rejection requires false_premise")
        if self.evaluator == "evidence_grounded" and not (self.evidence and self.evidence.strip()):
            raise ValueError("evidence_grounded requires supporting evidence")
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
    return load_jsonl_text(path.read_text(encoding="utf-8"), dataset_id, version)


def load_seed_dataset(dataset_id: str = "core", version: str = "1.0.0") -> DatasetSnapshot:
    packaged = files("mindtrace").joinpath("data", "seed", "core-v1.jsonl")
    if packaged.is_file():
        return _load_jsonl_text(packaged.read_text(encoding="utf-8"), dataset_id, version)
    source = Path(__file__).resolve().parents[3] / "datasets" / "seed" / "core-v1.jsonl"
    if not source.is_file():
        raise FileNotFoundError("the packaged seed dataset is unavailable")
    return load_jsonl(source, dataset_id, version)


def load_jsonl_text(source: str, dataset_id: str, version: str) -> DatasetSnapshot:
    return _load_jsonl_text(source, dataset_id, version)


def _load_jsonl_text(source: str, dataset_id: str, version: str) -> DatasetSnapshot:
    cases: list[DatasetCase] = []
    seen: set[str] = set()
    for line_number, line in enumerate(source.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(
                line,
                object_pairs_hook=_unique_json_object,
                parse_constant=_reject_json_constant,
                parse_float=_parse_finite_json_float,
            )
            case = DatasetCase.model_validate(value)
            if case.evaluator == "false_premise_rejection" and not (
                case.expected_answer or case.accepted_answers
            ):
                raise ValueError(
                    "answer-based evaluators require expected_answer or accepted_answers"
                )
        except (ValueError, ValidationError) as exc:
            raise DatasetValidationError(
                f"invalid dataset row at line {line_number}: {exc}"
            ) from exc
        if case.case_id in seen:
            raise DatasetValidationError(
                f"duplicate dataset case ID at line {line_number}: {case.case_id}"
            )
        seen.add(case.case_id)
        cases.append(case)
    if not cases:
        raise DatasetValidationError("dataset contains no cases")
    return DatasetSnapshot(dataset_id=dataset_id, version=version, cases=tuple(cases))
