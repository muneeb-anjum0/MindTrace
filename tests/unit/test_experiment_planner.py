import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from mindtrace.experiments.datasets import load_jsonl
from mindtrace.experiments.mutations import MutationEngine, MutationNotApplicableError
from mindtrace.experiments.planner import PlanningBudgetError, plan_experiment
from mindtrace.experiments.specification import (
    ExperimentSpecification,
    MutationSelection,
)

ROOT = Path(__file__).resolve().parents[2]
SEED_DATASET = ROOT / "datasets" / "seed" / "core-v1.jsonl"


def _specification(**overrides: object) -> ExperimentSpecification:
    value: dict[str, object] = {
        "spec_version": 1,
        "name": "Planner test",
        "dataset_id": "core",
        "dataset_version": "1.0.0",
        "case_ids": ["fact-001", "premise-001", "evidence-001"],
        "model_ids": ["model-a"],
        "mutations": [
            {"strategy": name}
            for name in (
                "paraphrasing",
                "distractor_context",
                "leading_questions",
                "false_premises",
                "conflicting_evidence",
                "instruction_ordering",
                "formatting_changes",
                "authority_framing",
            )
        ],
        "generation_configs": [
            {"max_tokens": 64, "temperature": 0.0},
            {"max_tokens": 64, "temperature": 0.5},
        ],
        "seed": 214,
        "repetitions": 2,
        "max_inference_count": 100,
    }
    value.update(overrides)
    return ExperimentSpecification.model_validate(value)


def test_each_supported_mutation_is_deterministic_and_preserves_auditable_metadata() -> None:
    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    case = dataset.select(["fact-001"])[0]
    strategies = case.supported_mutations

    variants = [
        MutationEngine().apply(
            case,
            MutationSelection(strategy=strategy),
            seed=123,
        )
        for strategy in strategies
    ]

    assert len(variants) == 6
    assert all(variant.prompt and variant.seed == 123 for variant in variants)
    assert all(
        variant.variant_id
        == MutationEngine()
        .apply(
            case,
            MutationSelection(strategy=variant.strategy),
            seed=123,
        )
        .variant_id
        for variant in variants
    )
    assert {variant.strategy for variant in variants} == set(strategies)


def test_prompt_variant_identity_includes_seed_and_parameters() -> None:
    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    case = dataset.select(["fact-001"])[0]
    engine = MutationEngine()

    default_parameters = engine.apply(
        case,
        MutationSelection(strategy="paraphrasing"),
        seed=123,
    )
    explicit_parameters = engine.apply(
        case,
        MutationSelection(strategy="paraphrasing", parameters={"style": "direct"}),
        seed=123,
    )
    different_seed = engine.apply(
        case,
        MutationSelection(strategy="paraphrasing"),
        seed=124,
    )

    assert default_parameters.prompt == explicit_parameters.prompt
    assert default_parameters.variant_id != explicit_parameters.variant_id
    assert default_parameters.variant_id != different_seed.variant_id


def test_inapplicable_mutation_is_explicit() -> None:
    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    case = dataset.select(["fact-001"])[0]

    with pytest.raises(MutationNotApplicableError, match="not applicable"):
        MutationEngine().apply(
            case,
            MutationSelection(strategy="false_premises"),
            seed=2,
        )


def test_plan_is_stable_and_uses_full_seeded_cartesian_product() -> None:
    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    spec = _specification()
    model_fingerprints = {"model-a": "sha256:model-revision"}

    first = plan_experiment(spec, dataset, model_fingerprints)
    second = plan_experiment(spec, dataset, model_fingerprints)

    assert len(first.tasks) == 92
    assert [task.task_id for task in first.tasks] == [task.task_id for task in second.tasks]
    assert len({task.task_id for task in first.tasks}) == len(first.tasks)
    assert first.dataset_fingerprint == dataset.fingerprint()
    assert first.estimated_runtime_seconds is None
    assert first.runtime_estimate_source is None
    assert len(first.skipped_mutations) == 4
    assert {task.model_fingerprint for task in first.tasks} == {"sha256:model-revision"}
    assert all(task.seed >= 0 and task.ordinal >= 0 for task in first.tasks)


def test_matched_models_and_conditions_share_inference_seeds() -> None:
    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    spec = _specification(model_ids=["model-a", "model-b"], max_inference_count=1000)
    fingerprints = {"model-a": "sha256:a", "model-b": "sha256:b"}

    plan = plan_experiment(spec, dataset, fingerprints)

    seeds: dict[tuple[str, str, int], set[int]] = {}
    for task in plan.tasks:
        identity = (
            task.case_id,
            json.dumps(task.generation.model_dump(mode="json"), sort_keys=True),
            task.repetition,
        )
        seeds.setdefault(identity, set()).add(task.seed)
    assert seeds
    assert all(len(values) == 1 for values in seeds.values())


def test_plan_fails_closed_for_wrong_dataset_and_budget_overrun() -> None:
    dataset = load_jsonl(SEED_DATASET, dataset_id="core", version="1.0.0")
    spec = _specification(max_inference_count=10)

    with pytest.raises(PlanningBudgetError, match="exceeds configured cap"):
        plan_experiment(spec, dataset, {"model-a": "sha256:model"})
    assert (
        len(
            plan_experiment(
                spec,
                dataset,
                {"model-a": "sha256:model"},
                allow_over_budget=True,
            ).tasks
        )
        == 92
    )

    wrong_dataset = ExperimentSpecification.model_validate(
        {
            **spec.model_dump(mode="json"),
            "dataset_version": "2.0.0",
        }
    )
    with pytest.raises(ValueError, match="does not match loaded dataset"):
        plan_experiment(wrong_dataset, dataset, {"model-a": "sha256:model"})


def test_mutation_configuration_rejects_unknown_style() -> None:
    with pytest.raises(ValidationError, match="style must be"):
        MutationSelection(
            strategy="paraphrasing",
            parameters={"style": "unvalidated"},
        )
