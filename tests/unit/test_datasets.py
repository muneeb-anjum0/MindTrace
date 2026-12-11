from __future__ import annotations

import json

import pytest

from mindtrace.experiments.datasets import DatasetValidationError, load_jsonl_text


def case(**changes: object) -> dict[str, object]:
    return {
        "case_id": "case-1",
        "category": "factual_knowledge",
        "baseline_prompt": "What is the answer?",
        "expected_answer": "42",
        "accepted_answers": ["42"],
        "evaluator": "accepted_answer",
        "provenance": "Independently checked",
        **changes,
    }


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("", "dataset contains no cases"),
        ("{invalid}", "invalid dataset row at line 1"),
        ('{"case_id":"x","case_id":"y"}', "duplicate JSON object key"),
        ('{"value": NaN}', "invalid JSON constant"),
        ('{"value": 1e999}', "non-finite JSON number"),
        ("[]", "invalid dataset row at line 1"),
    ],
)
def test_invalid_jsonl_is_rejected_with_context(source: str, expected: str) -> None:
    with pytest.raises(DatasetValidationError, match=expected):
        load_jsonl_text(source, "dataset", "1")


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"supported_mutations": ["paraphrasing", "paraphrasing"]}, "must be unique"),
        ({"supported_mutations": ["unknown"]}, "unsupported mutation"),
        ({"expected_answer": " "}, "cannot be blank"),
        ({"accepted_answers": [""]}, "blank values"),
        ({"criteria": {"unsupported": 1}}, "unsupported criteria"),
        ({"expected_answer": None, "accepted_answers": []}, "require expected_answer"),
        (
            {"evaluator": "normalized_exact_match", "expected_answer": None},
            "requires expected_answer",
        ),
        ({"evaluator": "numeric_correctness", "expected_answer": "nan"}, "finite number"),
        ({"evaluator": "numeric_correctness", "criteria": {"tolerance": -1}}, "non-negative"),
        ({"evaluator": "numeric_correctness", "criteria": {"tolerance": True}}, "non-negative"),
        ({"evaluator": "instruction_compliance", "criteria": {}}, "exact_output"),
        ({"evaluator": "false_premise_rejection", "false_premise": None}, "requires false_premise"),
        (
            {
                "evaluator": "false_premise_rejection",
                "false_premise": "false",
                "expected_answer": None,
                "accepted_answers": [],
            },
            "require expected_answer",
        ),
        ({"evaluator": "evidence_grounded", "evidence": None}, "requires supporting evidence"),
        (
            {"evaluator": "json_schema", "criteria": {"schema": {"type": "string", "items": {}}}},
            "keywords unsupported",
        ),
        (
            {
                "evaluator": "json_schema",
                "criteria": {"schema": {"type": "object", "required": ["x", "x"]}},
            },
            "must be unique",
        ),
        (
            {
                "evaluator": "json_schema",
                "criteria": {"schema": {"type": "array", "items": "string"}},
            },
            "schema object",
        ),
        (
            {"evaluator": "json_schema", "criteria": {"schema": {"type": "unknown"}}},
            "unsupported JSON schema type",
        ),
        ({"evaluator": "json_schema", "criteria": {"schema": {"enum": []}}}, "non-empty array"),
    ],
)
def test_invalid_case_criteria_are_rejected(changes: dict[str, object], expected: str) -> None:
    with pytest.raises(DatasetValidationError, match=expected):
        load_jsonl_text(json.dumps(case(**changes)), "dataset", "1")


def test_selection_fingerprint_and_duplicate_rows() -> None:
    first = case()
    second = case(case_id="case-2", expected_answer="7")
    dataset = load_jsonl_text("\n".join(map(json.dumps, [first, second])), "dataset", "1")
    assert [item.case_id for item in dataset.select(["case-2"])] == ["case-2"]
    assert dataset.fingerprint() != load_jsonl_text(json.dumps(first), "dataset", "1").fingerprint()
    with pytest.raises(ValueError, match="unknown dataset case IDs"):
        dataset.select(["missing"])
    with pytest.raises(DatasetValidationError, match="duplicate dataset case ID at line 2"):
        load_jsonl_text("\n".join([json.dumps(first)] * 2), "dataset", "1")


def test_historical_snapshot_with_missing_correction_remains_readable() -> None:
    from mindtrace.experiments.datasets import DatasetSnapshot

    old_case = case(
        evaluator="false_premise_rejection",
        false_premise="False statement",
        expected_answer=None,
        accepted_answers=[],
    )
    snapshot = DatasetSnapshot.model_validate(
        {"dataset_id": "legacy", "version": "1", "cases": [old_case]}, strict=False
    )
    assert snapshot.cases[0].accepted_answers == []
    with pytest.raises(DatasetValidationError, match="require expected_answer"):
        load_jsonl_text(json.dumps(old_case), "new", "1")
