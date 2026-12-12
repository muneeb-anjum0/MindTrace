import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from mindtrace.experiments.datasets import (
    DatasetValidationError,
    load_jsonl,
)
from mindtrace.experiments.specification import (
    ExperimentSpecification,
    load_specification,
)

ROOT = Path(__file__).resolve().parents[2]
SEED_DATASET = ROOT / "datasets" / "seed" / "core-v1.jsonl"
SMOKE_EXPERIMENT = ROOT / "configs" / "examples" / "phase2-smoke.yaml"


def _specification() -> dict[str, object]:
    return {
        "spec_version": 1,
        "name": "Focused smoke experiment",
        "dataset_id": "core",
        "dataset_version": "1.0.0",
        "model_ids": ["model-a"],
        "seed": 42,
        "repetitions": 1,
    }


def test_seed_dataset_has_48_hand_checkable_cases_across_six_categories() -> None:
    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")

    assert len(dataset.cases) == 48
    assert {case.category for case in dataset.cases} == {
        "factual_knowledge",
        "arithmetic",
        "logical_reasoning",
        "instruction_following",
        "evidence_qa",
        "false_premise",
    }
    assert len({case.case_id for case in dataset.cases}) == 48
    assert all(case.provenance for case in dataset.cases)
    assert dataset.fingerprint() == dataset.model_copy().fingerprint()


def test_specification_rejects_unknown_fields_and_mutation_parameters() -> None:
    unknown_field = {**_specification(), "unrecognized": True}
    with pytest.raises(ValidationError):
        ExperimentSpecification.model_validate(unknown_field)

    bad_mutation = {
        **_specification(),
        "mutations": [{"strategy": "paraphrasing", "parameters": {"temperature": 0.8}}],
    }
    with pytest.raises(ValidationError, match="unsupported parameters"):
        ExperimentSpecification.model_validate(bad_mutation)


def test_specification_loads_yaml_safely(tmp_path: Path) -> None:
    path = tmp_path / "experiment.yaml"
    path.write_text(
        "spec_version: 1\n"
        "name: smoke\n"
        "dataset_id: core\n"
        "dataset_version: 1.0.0\n"
        "model_ids: [model-a]\n"
        "seed: 7\n"
        "repetitions: 1\n",
        encoding="utf-8",
    )

    assert load_specification(path).seed == 7


def test_documented_smoke_experiment_specification_is_valid() -> None:
    specification = load_specification(SMOKE_EXPERIMENT)

    assert specification.case_ids == ["fact-001"]
    assert specification.repetitions == 1
    assert specification.max_inference_count == 1


def test_dataset_rejects_duplicate_case_ids(tmp_path: Path) -> None:
    row = {
        "case_id": "duplicate",
        "category": "factual_knowledge",
        "baseline_prompt": "Question?",
        "expected_answer": "Answer",
        "accepted_answers": ["Answer"],
        "evaluator": "accepted_answer",
        "provenance": "Manually checked.",
    }
    path = tmp_path / "duplicate.jsonl"
    encoded = json.dumps(row)
    path.write_text(f"{encoded}\n{encoded}\n", encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="duplicate dataset case ID"):
        load_jsonl(path, dataset_id="duplicate", version="1")


def test_specification_rejects_duplicate_generation_settings() -> None:
    value = {
        **_specification(),
        "generation_configs": [
            {"max_tokens": 16, "temperature": 0.0},
            {"max_tokens": 16, "temperature": 0.0, "top_p": 1.0},
        ],
    }
    with pytest.raises(ValidationError, match="generation_configs must be unique"):
        ExperimentSpecification.model_validate(value)
