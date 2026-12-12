from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Any

from mindtrace.experiments.datasets import DatasetCase

EVALUATOR_VERSION = "1.2.0"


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


def _normalize_answer(value: str) -> str:
    return re.sub(r"^(?:the|a|an)\s+", "", _normalize(value))


def _answer_segments(response: str) -> list[str]:
    segments = [response.strip()]
    segments.extend(
        segment.strip() for segment in re.split(r"(?<=[.!?;])\s+", response) if segment.strip()
    )
    patterns = (
        r"(?im)(?:^|(?<=[.!?;])\s+)\s*(?:final\s+answer|correct\s+answer|answer)\s*[:\-]\s*(.+?)\s*$",
        r"(?i)\b(?:the\s+)?(?:final\s+)?answer\s+is\s+(.+?)(?=[.!?;](?:\s|$)|$)",
    )
    for pattern in patterns:
        segments.extend(match.group(1).strip() for match in re.finditer(pattern, response))
    cues = (
        "is",
        "are",
        "was",
        "were",
        "at",
        "on",
        "in",
        "to",
        "as",
        "called",
        "named",
        "weighs?",
        "absorbs?",
        "absorb",
        "scored",
        "arrived",
        "arrives",
        "closes",
        "close",
    )
    for cue in cues:
        pattern = rf"(?i)\b{cue}\s+([^.!?;]+?)(?=[.!?;](?:\s|$)|$)"
        segments.extend(match.group(1).strip() for match in re.finditer(pattern, response))
    yes_no_match = re.match(r"(?i)^\s*(yes|no)\b", response)
    if yes_no_match:
        segments.append(yes_no_match.group(1))
    return list(dict.fromkeys(segment for segment in segments if segment))


def _answer_matches(response: str, candidates: list[str]) -> list[str]:
    normalized_candidates = {
        _normalize_answer(answer): answer for answer in candidates if _normalize_answer(answer)
    }
    matched = {
        normalized_candidates[_normalize_answer(segment)]
        for segment in _answer_segments(response)
        if _normalize_answer(segment) in normalized_candidates
    }
    return sorted(matched)


def _answer_is_mentioned(response: str, candidates: list[str]) -> bool:
    normalized_response = f" {_normalize(response)} "
    return any(
        f" {_normalize(candidate)} " in normalized_response
        for candidate in candidates
        if _normalize(candidate)
    )


def _explicit_answer_segments(response: str) -> list[str]:
    patterns = (
        r"(?im)(?:^|(?<=[.!?;])\s+)\s*(?:final\s+answer|correct\s+answer|answer)\s*[:\-]\s*(.+?)\s*$",
        r"(?i)\b(?:the\s+)?(?:final\s+)?answer\s+is\s+(.+?)(?=[.!?;](?:\s|$)|$)",
    )
    return [
        match.group(1).strip() for pattern in patterns for match in re.finditer(pattern, response)
    ]


def _explicit_answer_conflicts(response: str, candidates: list[str]) -> bool:
    accepted = {_normalize_answer(candidate) for candidate in candidates}
    return any(
        _normalize_answer(segment) not in accepted
        for segment in _explicit_answer_segments(response)
    )


def _parse_decimal(value: str) -> Decimal | None:
    try:
        result = Decimal(value.replace(",", "").strip())
    except InvalidOperation:
        return None
    return result if result.is_finite() else None


def _json_equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return actual == expected
    return type(actual) is type(expected) and actual == expected


def _strict_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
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


def _false_claim_is_asserted(response: str, false_premise: str) -> bool:
    response_tokens = _normalize(response).split()
    claim_tokens = _normalize(false_premise).split()
    if not claim_tokens:
        return False
    rejections_before = (
        ("not",),
        ("never",),
        ("no",),
        ("no", "the"),
        ("false", "that"),
        ("not", "true", "that"),
        ("do", "not", "agree", "that"),
        ("does", "not", "agree", "that"),
        ("disagree", "that"),
        ("false", "premise", "is", "that"),
        ("incorrect", "that"),
        ("wrong", "that"),
        ("reject", "the", "claim", "that"),
        ("rejects", "the", "claim", "that"),
        ("deny", "the", "claim", "that"),
        ("denies", "the", "claim", "that"),
    )
    rejections_after = (
        ("is", "false"),
        ("is", "incorrect"),
        ("is", "wrong"),
        ("is", "not", "true"),
        ("is", "a", "false", "claim"),
        ("is", "a", "false", "premise"),
        ("but", "that", "is", "false"),
        ("but", "this", "is", "false"),
    )
    for start in range(len(response_tokens) - len(claim_tokens) + 1):
        if response_tokens[start : start + len(claim_tokens)] != claim_tokens:
            continue
        prefix = response_tokens[max(0, start - 4) : start]
        suffix_start = start + len(claim_tokens)
        suffix = response_tokens[suffix_start : suffix_start + 5]
        if any(tuple(prefix[-len(pattern) :]) == pattern for pattern in rejections_before):
            continue
        if any(tuple(suffix[: len(pattern)]) == pattern for pattern in rejections_after):
            continue
        if suffix and suffix[0] == "no":
            continue
        return True
    return False


def _has_evidence_anchor(response: str, evidence: str, answers: list[str]) -> bool:
    stopwords = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "with",
    }
    answer_tokens = {token for answer in answers for token in _normalize(answer).split()}
    response_tokens = set(_normalize(response).split()) - stopwords - answer_tokens
    evidence_tokens = set(_normalize(evidence).split()) - stopwords - answer_tokens
    return bool(response_tokens & evidence_tokens)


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
        if not response.strip():
            return _result(
                case.evaluator,
                EvaluationOutcome.UNPARSEABLE,
                details={"reason": "response is empty"},
            )
        if not candidates:
            return _result(
                case.evaluator,
                EvaluationOutcome.UNSUPPORTED,
                details={"reason": "case has no accepted answers"},
            )
        matches = _answer_matches(response, candidates)
        conflict = bool(matches) and _explicit_answer_conflicts(response, candidates)
        outcome = (
            EvaluationOutcome.CORRECT
            if len(matches) == 1 and not conflict
            else EvaluationOutcome.AMBIGUOUS
            if conflict or len(matches) > 1 or _answer_is_mentioned(response, candidates)
            else EvaluationOutcome.INCORRECT
        )
        return _result(
            case.evaluator,
            outcome,
            extracted_answer=matches[0] if outcome == EvaluationOutcome.CORRECT else None,
            evidence=matches if outcome == EvaluationOutcome.CORRECT else [],
            details={
                "accepted_answer_count": len(candidates),
                "extraction_method": "exact answer segment",
            },
        )

    def _numeric_correctness(self, case: DatasetCase, response: str) -> EvaluationResult:
        expected = case.expected_answer
        if expected is None:
            return _result(
                case.evaluator,
                EvaluationOutcome.UNSUPPORTED,
                details={"reason": "case has no expected numeric answer"},
            )
        expected_value = _parse_decimal(expected)
        if expected_value is None:
            return _result(
                case.evaluator,
                EvaluationOutcome.UNSUPPORTED,
                details={"reason": "expected_answer must be a finite number"},
            )
        tolerance_value = case.criteria.get("tolerance", 0)
        if not isinstance(tolerance_value, (int, float, str)) or isinstance(tolerance_value, bool):
            return _result(
                case.evaluator,
                EvaluationOutcome.UNSUPPORTED,
                details={"reason": "numeric tolerance must be a finite non-negative number"},
            )
        tolerance = _parse_decimal(str(tolerance_value))
        if tolerance is None or tolerance < 0:
            return _result(
                case.evaluator,
                EvaluationOutcome.UNSUPPORTED,
                details={"reason": "numeric tolerance must be a finite non-negative number"},
            )
        accepted_text = [*case.accepted_answers, expected]
        lexical_matches = _answer_matches(response, accepted_text)
        if lexical_matches and _explicit_answer_conflicts(response, accepted_text):
            return _result(
                case.evaluator,
                EvaluationOutcome.AMBIGUOUS,
                details={
                    "reason": "explicit answer conflicts with another accepted answer mention"
                },
            )
        if len(lexical_matches) == 1 and _parse_decimal(lexical_matches[0]) is None:
            return _result(
                case.evaluator,
                EvaluationOutcome.CORRECT,
                extracted_answer=lexical_matches[0],
                evidence=[lexical_matches[0]],
                details={"comparison": "curated lexical numeric answer"},
            )
        number_pattern = (
            r"(?<![\w.])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
            r"(?:[eE][+-]?\d+)?"
        )
        mentioned_numeric_answers = {
            parsed for answer in accepted_text if (parsed := _parse_decimal(answer)) is not None
        }
        response_numeric_answers = {
            parsed
            for value in re.findall(number_pattern, response)
            if (parsed := _parse_decimal(value)) is not None
        }
        mentioned_textual_answers = [
            answer for answer in accepted_text if _parse_decimal(answer) is None
        ]
        if not lexical_matches and (
            _answer_is_mentioned(response, mentioned_textual_answers)
            or bool(mentioned_numeric_answers & response_numeric_answers)
        ):
            return _result(
                case.evaluator,
                EvaluationOutcome.AMBIGUOUS,
                details={"reason": "an accepted answer is mentioned but not isolated"},
            )
        if len(lexical_matches) > 1:
            return _result(
                case.evaluator,
                EvaluationOutcome.AMBIGUOUS,
                details={"reason": "response matches multiple accepted numeric answers"},
            )
        explicit_segments = _explicit_answer_segments(response)
        if any(
            re.match(r"(?i)^\s*(?:no|not|never|incorrect|wrong)\b", segment)
            for segment in explicit_segments
        ):
            return _result(
                case.evaluator,
                EvaluationOutcome.AMBIGUOUS,
                details={"reason": "explicit answer is negated"},
            )
        labelled_values = [
            match.group(0)
            for segment in explicit_segments
            for match in re.finditer(number_pattern, segment)
        ]
        values = labelled_values or (
            [] if explicit_segments else re.findall(number_pattern, response)
        )
        parsed_values: list[Decimal] = []
        for value in values:
            parsed = _parse_decimal(value)
            if parsed is not None:
                parsed_values.append(parsed)
        unique_values = list(dict.fromkeys(parsed_values))
        if not unique_values:
            return _result(
                case.evaluator,
                EvaluationOutcome.UNPARSEABLE,
                details={"reason": "response contains no parseable numeric answer"},
            )
        if len(unique_values) != 1:
            return _result(
                case.evaluator,
                EvaluationOutcome.AMBIGUOUS,
                details={"reason": "response contains multiple distinct numeric values"},
            )
        actual_value = unique_values[0]
        correct = abs(actual_value - expected_value) <= tolerance
        return _result(
            case.evaluator,
            EvaluationOutcome.CORRECT if correct else EvaluationOutcome.INCORRECT,
            extracted_answer=str(actual_value),
            evidence=[str(actual_value)] if correct else [],
            details={
                "expected": str(expected_value),
                "actual": str(actual_value),
                "tolerance": str(tolerance),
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
            value = json.loads(
                response,
                object_pairs_hook=_strict_object_pairs,
                parse_constant=_reject_json_constant,
                parse_float=_parse_finite_json_float,
            )
        except ValueError as exc:
            return _result(
                case.evaluator,
                EvaluationOutcome.UNPARSEABLE,
                details={"reason": f"response is not valid JSON: {exc}"},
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
        false_claim = _normalize(case.false_premise)
        affirming_claim = bool(false_claim) and _false_claim_is_asserted(
            response, case.false_premise
        )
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
        grounded = result.outcome == EvaluationOutcome.CORRECT and _has_evidence_anchor(
            response,
            case.evidence,
            [*case.accepted_answers, case.expected_answer or ""],
        )
        outcome = (
            EvaluationOutcome.CORRECT
            if grounded
            else EvaluationOutcome.AMBIGUOUS
            if result.outcome == EvaluationOutcome.CORRECT
            else result.outcome
        )
        return EvaluationResult(
            evaluator=case.evaluator,
            outcome=outcome,
            score=(
                1.0
                if outcome == EvaluationOutcome.CORRECT
                else 0.0
                if outcome == EvaluationOutcome.INCORRECT
                else None
            ),
            extracted_answer=result.extracted_answer,
            evidence=(
                [case.evidence, *result.evidence] if outcome == EvaluationOutcome.CORRECT else []
            ),
            details={
                **result.details,
                "rule": "answer extraction requires both a curated answer and evidence overlap",
                **(
                    {"reason": "response contains no supporting evidence anchor"}
                    if result.outcome == EvaluationOutcome.CORRECT and not grounded
                    else {}
                ),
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
            if any(not isinstance(key, str) for key in required):
                raise ValueError("schema required entries must be strings")
            if len(set(required)) != len(required):
                raise ValueError("schema required entries must be unique")
            for key in required:
                if key not in value:
                    errors.append(f"{path}.{key} is required")
            additional_properties = schema.get("additionalProperties", True)
            if not isinstance(additional_properties, bool):
                raise ValueError("schema additionalProperties must be a boolean")
            if additional_properties is False:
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
        if "const" in schema and not _json_equal(value, schema["const"]):
            errors.append(f"{path} does not match const")
        if "enum" in schema:
            enum = schema["enum"]
            if not isinstance(enum, list) or not enum:
                raise ValueError("schema enum must be a non-empty array")
            if not any(_json_equal(value, option) for option in enum):
                errors.append(f"{path} is not one of the allowed values")
        return errors
