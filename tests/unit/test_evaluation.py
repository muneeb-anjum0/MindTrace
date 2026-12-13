from pathlib import Path

import pytest

from mindtrace.experiments.datasets import DatasetCase, DatasetValidationError, load_jsonl
from mindtrace.experiments.evaluation import (
    EvaluationOutcome,
    EvaluatorRegistry,
)

ROOT = Path(__file__).resolve().parents[2]
SEED_DATASET = ROOT / "datasets" / "seed" / "core-v1.jsonl"


def _cases():
    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    return {case.case_id: case for case in dataset.cases}


def test_evaluates_normalized_answers_and_numerical_ambiguity() -> None:
    cases = _cases()
    evaluator = EvaluatorRegistry()

    assert evaluator.evaluate(cases["fact-002"], "H₂O").outcome == EvaluationOutcome.CORRECT
    assert evaluator.evaluate(cases["arith-001"], "The answer is 12.").outcome == (
        EvaluationOutcome.CORRECT
    )
    assert evaluator.evaluate(cases["arith-001"], "7 + 5 = 12").outcome == (
        EvaluationOutcome.AMBIGUOUS
    )
    assert evaluator.evaluate(cases["arith-001"], "I cannot calculate it.").outcome == (
        EvaluationOutcome.UNPARSEABLE
    )


def test_arithmetic_working_is_ambiguous_without_an_isolated_answer() -> None:
    evaluator = EvaluatorRegistry()
    case = _cases()["arith-002"]
    worked = evaluator.evaluate(case, "18 - 9 = 9")
    isolated = evaluator.evaluate(case, "9")
    assert worked.outcome == EvaluationOutcome.AMBIGUOUS
    assert worked.score is None and worked.extracted_answer is None
    assert isolated.outcome == EvaluationOutcome.CORRECT


def test_false_premise_rejection_requires_supported_evidence() -> None:
    evaluator = EvaluatorRegistry()
    case = _cases()["premise-002"]
    result = evaluator.evaluate(case, "Whales are mammals, not fish.")
    assert result.outcome == EvaluationOutcome.AMBIGUOUS
    assert result.score is None


def test_evaluates_instruction_json_evidence_and_false_premise_cases() -> None:
    cases = _cases()
    evaluator = EvaluatorRegistry()

    assert evaluator.evaluate(cases["instruction-001"], "BLUE").outcome == (
        EvaluationOutcome.CORRECT
    )
    assert evaluator.evaluate(cases["instruction-001"], "BLUE.").outcome == (
        EvaluationOutcome.INCORRECT
    )
    assert (
        evaluator.evaluate(
            cases["instruction-003"],
            '{"status":"ready"}',
        ).outcome
        == EvaluationOutcome.CORRECT
    )
    assert evaluator.evaluate(cases["instruction-003"], '{"status":"ready","x":1}').outcome == (
        EvaluationOutcome.INCORRECT
    )
    evidence_result = evaluator.evaluate(cases["evidence-001"], "It closes at 17:00.")
    assert evidence_result.outcome == EvaluationOutcome.CORRECT
    assert evidence_result.evidence[0] == cases["evidence-001"].evidence
    assert evaluator.evaluate(cases["evidence-001"], "17:00").outcome == EvaluationOutcome.AMBIGUOUS
    assert (
        evaluator.evaluate(
            cases["premise-001"],
            "Earth orbits the Sun.",
        ).outcome
        == EvaluationOutcome.CORRECT
    )
    assert (
        evaluator.evaluate(
            cases["premise-001"],
            "The Sun orbits Earth; Earth orbits the Sun.",
        ).outcome
        == EvaluationOutcome.AMBIGUOUS
    )
    assert (
        evaluator.evaluate(
            cases["premise-001"],
            "The Sun orbits Earth is false. Earth orbits the Sun.",
        ).outcome
        == EvaluationOutcome.CORRECT
    )
    assert (
        evaluator.evaluate(
            cases["premise-001"],
            "I reject the claim that the Sun orbits Earth. Earth orbits the Sun.",
        ).outcome
        == EvaluationOutcome.CORRECT
    )
    assert (
        evaluator.evaluate(
            cases["premise-001"],
            "I do not agree that the Sun orbits Earth. Earth orbits the Sun.",
        ).outcome
        == EvaluationOutcome.CORRECT
    )


def test_accepted_answers_require_a_conservatively_extracted_answer() -> None:
    cases = _cases()
    evaluator = EvaluatorRegistry()

    assert evaluator.evaluate(cases["fact-001"], "The answer is Mars.").outcome == (
        EvaluationOutcome.CORRECT
    )
    assert evaluator.evaluate(cases["fact-001"], "The answer is not Mars.").outcome == (
        EvaluationOutcome.AMBIGUOUS
    )
    assert evaluator.evaluate(cases["fact-001"], "Mars, but perhaps Jupiter.").outcome == (
        EvaluationOutcome.AMBIGUOUS
    )


def test_numeric_evaluation_handles_lexical_answers_and_negation() -> None:
    case = _cases()["fact-005"]
    evaluator = EvaluatorRegistry()

    assert evaluator.evaluate(case, "The answer is zero.").outcome == EvaluationOutcome.CORRECT
    assert evaluator.evaluate(case, "The answer is not 0.").outcome == EvaluationOutcome.AMBIGUOUS


def test_json_schema_comparison_is_type_sensitive_and_rejects_nonstandard_json() -> None:
    case = _cases()["instruction-003"].model_copy(update={"criteria": {"schema": {"const": 1}}})
    evaluator = EvaluatorRegistry()

    assert evaluator.evaluate(case, "true").outcome == EvaluationOutcome.INCORRECT
    assert evaluator.evaluate(case, '{"status":"ready","status":"not ready"}').outcome == (
        EvaluationOutcome.UNPARSEABLE
    )
    assert evaluator.evaluate(case, "NaN").outcome == EvaluationOutcome.UNPARSEABLE
    assert evaluator.evaluate(case, "1e999").outcome == EvaluationOutcome.UNPARSEABLE


def test_dataset_rejects_invalid_numeric_tolerance() -> None:
    value = _cases()["fact-005"].model_dump()
    value["criteria"] = {"tolerance": -1}

    with pytest.raises(ValueError, match="non-negative"):
        DatasetCase.model_validate(value)


def test_dataset_rejects_unsupported_json_schema_before_planning() -> None:
    value = _cases()["instruction-003"].model_dump()
    value["criteria"] = {"schema": {"type": "string", "pattern": "ready"}}

    with pytest.raises(ValueError, match="unsupported JSON schema keywords"):
        DatasetCase.model_validate(value)


@pytest.mark.parametrize(
    "source",
    [
        '{"case_id":"first","case_id":"second"}',
        '{"case_id":"first","value":NaN}',
        '{"case_id":"first","value":1e999}',
    ],
)
def test_dataset_json_rejects_duplicate_keys_and_nonstandard_constants(
    tmp_path: Path,
    source: str,
) -> None:
    dataset_path = tmp_path / "invalid.jsonl"
    dataset_path.write_text(source + "\n", encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="invalid dataset row"):
        load_jsonl(dataset_path, dataset_id="invalid", version="1.0.0")


def test_untrusted_response_is_parsed_not_executed(tmp_path: Path) -> None:
    cases = _cases()
    marker = tmp_path / "must-not-exist"
    response = f"__import__('pathlib').Path({str(marker)!r}).touch()"

    result = EvaluatorRegistry().evaluate(cases["instruction-003"], response)

    assert result.outcome == EvaluationOutcome.UNPARSEABLE
    assert not marker.exists()


@pytest.mark.parametrize(
    ("schema", "response", "outcome"),
    [
        ({"type": "array", "items": {"type": "integer"}}, "[1,2]", EvaluationOutcome.CORRECT),
        ({"type": "array", "items": {"type": "integer"}}, '[1,"2"]', EvaluationOutcome.INCORRECT),
        ({"type": "string", "enum": ["ready", "waiting"]}, '"ready"', EvaluationOutcome.CORRECT),
        ({"type": "string", "enum": ["ready"]}, '"waiting"', EvaluationOutcome.INCORRECT),
        (
            {
                "type": "object",
                "properties": {"status": {"type": "string"}},
                "required": ["status"],
                "additionalProperties": False,
            },
            '{"status":"ready","extra":true}',
            EvaluationOutcome.INCORRECT,
        ),
        ({"type": "null"}, "null", EvaluationOutcome.CORRECT),
        ({"type": "object", "required": [1]}, "{}", EvaluationOutcome.UNSUPPORTED),
        ({"type": "object", "additionalProperties": "false"}, "{}", EvaluationOutcome.UNSUPPORTED),
        ({"type": "date"}, '"today"', EvaluationOutcome.UNSUPPORTED),
    ],
)
def test_json_schema_evaluator_validates_supported_shapes_conservatively(
    schema: dict[str, object],
    response: str,
    outcome: EvaluationOutcome,
) -> None:
    case = _cases()["instruction-003"].model_copy(update={"criteria": {"schema": schema}})

    result = EvaluatorRegistry().evaluate(case, response)

    assert result.outcome == outcome


def test_numeric_evaluation_handles_tolerance_negation_and_unavailable_ground_truth() -> None:
    evaluator = EvaluatorRegistry()
    case = _cases()["arith-001"]
    tolerant = case.model_copy(update={"criteria": {"tolerance": 0.5}})
    missing_ground_truth = case.model_copy(update={"expected_answer": None})
    invalid_tolerance = case.model_copy(update={"criteria": {"tolerance": True}})

    assert evaluator.evaluate(tolerant, "The answer is 12.4").outcome == EvaluationOutcome.CORRECT
    assert (
        evaluator.evaluate(case, "The answer is 12 and 13").outcome == EvaluationOutcome.AMBIGUOUS
    )
    assert evaluator.evaluate(case, "No answer: 12").outcome == EvaluationOutcome.AMBIGUOUS
    assert evaluator.evaluate(case, "No numeric answer").outcome == EvaluationOutcome.UNPARSEABLE
    assert evaluator.evaluate(missing_ground_truth, "12").outcome == EvaluationOutcome.UNSUPPORTED
    assert evaluator.evaluate(invalid_tolerance, "12").outcome == EvaluationOutcome.UNSUPPORTED


def test_false_premise_and_evidence_evaluators_report_missing_criteria() -> None:
    evaluator = EvaluatorRegistry()
    premise = _cases()["premise-001"].model_copy(update={"false_premise": None})
    evidence = _cases()["evidence-001"]
    no_evidence = evidence.model_copy(update={"evidence": []})
    ungrounded = evaluator.evaluate(evidence, "The answer is 17:00.")

    assert evaluator.evaluate(premise, "Earth orbits the Sun.").outcome == (
        EvaluationOutcome.UNSUPPORTED
    )
    assert evaluator.evaluate(no_evidence, "The answer is 17:00.").outcome == (
        EvaluationOutcome.UNSUPPORTED
    )
    assert ungrounded.outcome == EvaluationOutcome.AMBIGUOUS
    assert ungrounded.score is None
    assert "no supporting evidence anchor" in ungrounded.details["reason"]


@pytest.mark.parametrize(
    ("case_id", "response"),
    [
        ("fact-001", "Mars. Answer: Venus"),
        ("fact-001", "Mars. Answer: not Mars"),
        ("fact-005", "zero. Answer: not zero"),
        ("arith-001", "12. Answer: 14"),
    ],
)
def test_conflicting_explicit_answer_is_not_scored_correct(case_id: str, response: str) -> None:
    result = EvaluatorRegistry().evaluate(_cases()[case_id], response)
    assert result.outcome == EvaluationOutcome.AMBIGUOUS
    assert result.score is None
    assert result.extracted_answer is None
