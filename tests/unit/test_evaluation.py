from pathlib import Path

from mindtrace.experiments.datasets import load_jsonl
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


def test_untrusted_response_is_parsed_not_executed(tmp_path: Path) -> None:
    cases = _cases()
    marker = tmp_path / "must-not-exist"
    response = f"__import__('pathlib').Path({str(marker)!r}).touch()"

    result = EvaluatorRegistry().evaluate(cases["instruction-003"], response)

    assert result.outcome == EvaluationOutcome.UNPARSEABLE
    assert not marker.exists()
