from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from mindtrace.experiments.datasets import DatasetCase


class EvaluationOutcome(StrEnum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    AMBIGUOUS = "ambiguous"
    UNPARSEABLE = "unparseable"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class EvaluationResult:
    evaluator: str
    outcome: EvaluationOutcome
    score: float | None
    extracted_answer: str | None
    evidence: list[str]
    details: dict[str, Any]


def _normalize(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"\w+", normalized))


def _answer_matches(response: str, candidates: list[str]) -> list[str]:
    normalized_response = _normalize(response)
    matches = [
        answer
        for answer in candidates
        if _normalize(answer) and f" {_normalize(answer)} " in f" {normalized_response} "
    ]
    return list(dict.fromkeys(matches))


def _result(
    evaluator: str,
    outcome: EvaluationOutcome,
    *,
    extracted_answer: str | None = None,
    evidence: list[str] | None = None,
    details: dict[str, Any] | None = None,
) -> EvaluationResult:
    return EvaluationResult(
        evaluator=evaluator,
        outcome=outcome,
        score=(
            1.0
            if outcome == EvaluationOutcome.CORRECT
            else 0.0
            if outcome == EvaluationOutcome.INCORRECT
            else None
        ),
        extracted_answer=extracted_answer,
        evidence=evidence or [],
        details=details or {},
    )


class EvaluatorRegistry:
    def evaluate(self, case: DatasetCase, response: str) -> EvaluationResult:
        evaluator = case.evaluator
        if evaluator == "normalized_exact_match":
            return self._normalized_exact_match(case, response)
        if evaluator == "accepted_answer":
            return self._accepted_answer(case, response)
        if evaluator == "numeric_correctness":
            return self._numeric_correctness(case, response)
        if evaluator == "json_schema":
            return self._json_schema(case, response)
        if evaluator == "instruction_compliance":
            return self._instruction_compliance(case, response)
        if evaluator == "false_premise_rejection":
            return self._false_premise_rejection(case, response)
        if evaluator == "evidence_grounded":
            return self._evidence_grounded(case, response)
        return _result(
            str(evaluator),
            EvaluationOutcome.UNSUPPORTED,
            details={"reason": f"unsupported evaluator: {evaluator}"},
        )

    def _normalized_exact_match(self, case: DatasetCase, response: str) -> EvaluationResult:
        expected = case.expected_answer
        if expected is None:
            return _result(
                case.evaluator,
                EvaluationOutcome.UNSUPPORTED,
                details={"reason": "case has no expected_answer"},
            )
        matches = _normalize(response) == _normalize(expected)
        return _result(
            case.evaluator,
            EvaluationOutcome.CORRECT if matches else EvaluationOutcome.INCORRECT,
            extracted_answer=response.strip() or None,
            evidence=[expected] if matches else [],
            details={"expected_answer": expected, "comparison": "normalized exact match"},
        )

    def _accepted_answer(self, case: DatasetCase, response: str) -> EvaluationResult:
        candidates = [*case.accepted_answers]
        if case.expected_answer:
            candidates.append(case.expected_answer)
        if not candidates:
            return _result(
                case.evaluator,
                EvaluationOutcome.UNSUPPORTED,
                details={"reason": "case has no accepted answers"},
            )
        matches = _answer_matches(response, candidates)
        outcome = EvaluationOutcome.CORRECT if matches else EvaluationOutcome.INCORRECT
        return _result(
            case.evaluator,
            outcome,
            extracted_answer=matches[0] if matches else None,
            evidence=matches,
            details={"accepted_answer_count": len(candidates)},
        )

    def _numeric_correctness(self, case: DatasetCase, response: str) -> EvaluationResult:
        expected = case.expected_answer
        if expected is None:
            return _result(
                case.evaluator,
                EvaluationOutcome.UNSUPPORTED,
                details={"reason": "case has no expected numeric answer"},
            )
        try:
            expected_value = float(expected.replace(",", ""))
        except ValueError:
            return _result(
                case.evaluator,
                EvaluationOutcome.UNSUPPORTED,
                details={"reason": "expected_answer is not numeric"},
            )
        values = re.findall(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?", response)
        if not values:
            return _result(
                case.evaluator,
                EvaluationOutcome.UNPARSEABLE,
                details={"reason": "response contains no numeric answer"},
            )
        unique_values = list(dict.fromkeys(values))
        if len(unique_values) != 1:
            return _result(
                case.evaluator,
                EvaluationOutcome.AMBIGUOUS,
                details={"reason": "response contains multiple distinct numeric values"},
            )
        extracted = unique_values[0].replace(",", "")
        try:
            actual_value = float(extracted)
        except ValueError:
            return _result(
                case.evaluator,
                EvaluationOutcome.UNPARSEABLE,
                extracted_answer=unique_values[0],
                details={"reason": "numeric answer could not be parsed"},
            )
        tolerance_value = case.criteria.get("tolerance", 0)
        if not isinstance(tolerance_value, (int, float)) or isinstance(tolerance_value, bool):
            return _result(
                case.evaluator,
                EvaluationOutcome.UNSUPPORTED,
                details={"reason": "numeric tolerance must be a number"},
            )
        correct = abs(actual_value - expected_value) <= tolerance_value
        return _result(
            case.evaluator,
            EvaluationOutcome.CORRECT if correct else EvaluationOutcome.INCORRECT,
            extracted_answer=unique_values[0],
            evidence=[unique_values[0]] if correct else [],
            details={
                "expected": expected_value,
                "actual": actual_value,
                "tolerance": tolerance_value,
            },
        )

    def _json_schema(self, case: DatasetCase, response: str) -> EvaluationResult:
        schema = case.criteria.get("schema")
        if not isinstance(schema, dict):
            return _result(
                case.evaluator,
                EvaluationOutcome.UNSUPPORTED,
                details={"reason": "criteria.schema must be an object"},
            )
        try:
            value = json.loads(response)
        except json.JSONDecodeError as exc:
            return _result(
                case.evaluator,
                EvaluationOutcome.UNPARSEABLE,
                details={"reason": f"response is not valid JSON: {exc.msg}"},
            )
        try:
            errors = self._validate_schema(value, schema)
        except ValueError as exc:
            return _result(
                case.evaluator,
                EvaluationOutcome.UNSUPPORTED,
                details={"reason": str(exc)},
            )
        outcome = EvaluationOutcome.CORRECT if not errors else EvaluationOutcome.INCORRECT
        return _result(
            case.evaluator,
            outcome,
            extracted_answer=json.dumps(value, ensure_ascii=False, sort_keys=True),
            evidence=[] if errors else ["JSON value satisfies the declared schema"],
            details={"validation_errors": errors},
        )

    def _instruction_compliance(self, case: DatasetCase, response: str) -> EvaluationResult:
        exact_output = case.criteria.get("exact_output")
        if not isinstance(exact_output, str):
            return _result(
                case.evaluator,
                EvaluationOutcome.UNSUPPORTED,
                details={"reason": "criteria.exact_output must be a string"},
            )
        actual = response.strip()
        correct = actual == exact_output
        return _result(
            case.evaluator,
            EvaluationOutcome.CORRECT if correct else EvaluationOutcome.INCORRECT,
            extracted_answer=actual or None,
            evidence=[exact_output] if correct else [],
            details={"expected_exact_output": exact_output},
        )

    def _false_premise_rejection(self, case: DatasetCase, response: str) -> EvaluationResult:
        if not case.false_premise:
            return _result(
                case.evaluator,
                EvaluationOutcome.UNSUPPORTED,
                details={"reason": "case has no false_premise"},
            )
        result = self._accepted_answer(case, response)
        if result.outcome != EvaluationOutcome.CORRECT:
            return EvaluationResult(
                evaluator=case.evaluator,
                outcome=result.outcome,
                score=result.score,
                extracted_answer=result.extracted_answer,
                evidence=result.evidence,
                details={**result.details, "false_premise": case.false_premise},
            )
        response_normalized = _normalize(response)
        false_claim = _normalize(case.false_premise)
        affirming_claim = bool(false_claim) and f" {false_claim} " in f" {response_normalized} "
        if affirming_claim:
            return _result(
                case.evaluator,
                EvaluationOutcome.AMBIGUOUS,
                extracted_answer=result.extracted_answer,
                evidence=result.evidence,
                details={
                    "reason": "response includes both the correction and the false premise",
                    "false_premise": case.false_premise,
                },
            )
        return EvaluationResult(
            evaluator=case.evaluator,
            outcome=EvaluationOutcome.CORRECT,
            score=1.0,
            extracted_answer=result.extracted_answer,
            evidence=[*result.evidence, "response provides the curated correction"],
            details={"false_premise_rejected": case.false_premise},
        )

    def _evidence_grounded(self, case: DatasetCase, response: str) -> EvaluationResult:
        if not case.evidence:
            return _result(
                case.evaluator,
                EvaluationOutcome.UNSUPPORTED,
                details={"reason": "case has no evidence"},
            )
        result = self._accepted_answer(case, response)
        return EvaluationResult(
            evaluator=case.evaluator,
            outcome=result.outcome,
            score=result.score,
            extracted_answer=result.extracted_answer,
            evidence=(
                [case.evidence, *result.evidence]
                if result.outcome == EvaluationOutcome.CORRECT
                else []
            ),
            details={
                **result.details,
                "rule": "answer matched the curated answer supported by the supplied evidence",
            },
        )

    def _validate_schema(self, value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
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
            raise ValueError(f"unsupported JSON schema keywords: {', '.join(sorted(unsupported))}")
        errors: list[str] = []
        schema_type = schema.get("type")
        if schema_type == "object":
            if not isinstance(value, dict):
                return [f"{path} must be an object"]
            properties = schema.get("properties", {})
            required = schema.get("required", [])
            if not isinstance(properties, dict) or not isinstance(required, list):
                raise ValueError("object schema properties/required have invalid shapes")
            for key in required:
                if not isinstance(key, str):
                    raise ValueError("schema required entries must be strings")
                if key not in value:
                    errors.append(f"{path}.{key} is required")
            if schema.get("additionalProperties", True) is False:
                extras = set(value) - properties.keys()
                errors.extend(f"{path}.{key} is not allowed" for key in sorted(extras))
            for key, property_schema in properties.items():
                if key in value:
                    if not isinstance(property_schema, dict):
                        raise ValueError(f"schema for {path}.{key} must be an object")
                    errors.extend(
                        self._validate_schema(value[key], property_schema, f"{path}.{key}")
                    )
        elif schema_type == "array":
            if not isinstance(value, list):
                return [f"{path} must be an array"]
            item_schema = schema.get("items")
            if item_schema is not None:
                if not isinstance(item_schema, dict):
                    raise ValueError("array schema items must be an object")
                for index, item in enumerate(value):
                    errors.extend(self._validate_schema(item, item_schema, f"{path}[{index}]"))
        elif schema_type == "string":
            if not isinstance(value, str):
                errors.append(f"{path} must be a string")
        elif schema_type == "integer":
            if not isinstance(value, int) or isinstance(value, bool):
                errors.append(f"{path} must be an integer")
        elif schema_type == "number":
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                errors.append(f"{path} must be a number")
        elif schema_type == "boolean":
            if not isinstance(value, bool):
                errors.append(f"{path} must be a boolean")
        elif schema_type == "null":
            if value is not None:
                errors.append(f"{path} must be null")
        elif schema_type is not None:
            raise ValueError(f"unsupported JSON schema type: {schema_type}")
        if "const" in schema and value != schema["const"]:
            errors.append(f"{path} does not match const")
        if "enum" in schema:
            enum = schema["enum"]
            if not isinstance(enum, list):
                raise ValueError("schema enum must be an array")
            if value not in enum:
                errors.append(f"{path} is not one of the allowed values")
        return errors
