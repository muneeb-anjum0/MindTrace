from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping
from dataclasses import dataclass

from mindtrace.experiments.datasets import DatasetCase, DatasetSnapshot
from mindtrace.experiments.evaluation import EVALUATOR_VERSION
from mindtrace.experiments.mutations import (
    MUTATION_ENGINE_VERSION,
    MutationEngine,
    MutationNotApplicableError,
    PromptVariant,
    prompt_variant_id,
    stable_seed,
)
from mindtrace.experiments.specification import (
    ExperimentSpecification,
    GenerationSettings,
)


@dataclass(frozen=True)
class PlannedTask:
    task_id: str
    ordinal: int
    model_id: str
    model_fingerprint: str
    case_id: str
    variant: PromptVariant
    generation: GenerationSettings
    repetition: int
    seed: int
    evaluator: str


@dataclass(frozen=True)
class SkippedMutation:
    case_id: str
    strategy: str
    reason: str


@dataclass(frozen=True)
class ExperimentPlan:
    specification_fingerprint: str
    dataset_fingerprint: str
    mutation_engine_version: str
    evaluator_version: str
    tasks: tuple[PlannedTask, ...]
    skipped_mutations: tuple[SkippedMutation, ...]
    estimated_runtime_seconds: float | None
    runtime_estimate_source: str | None


class PlanningError(ValueError):
    pass


class PlanningBudgetError(PlanningError):
    pass


def _fingerprint(value: object) -> str:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json", exclude_none=False)
    encoded = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _task_id(identity: dict[str, object]) -> str:
    encoded = json.dumps(
        identity,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def plan_experiment(
    specification: ExperimentSpecification,
    dataset: DatasetSnapshot,
    model_fingerprints: Mapping[str, str],
    *,
    allow_over_budget: bool = False,
    estimated_seconds_per_inference: float | None = None,
) -> ExperimentPlan:
    if specification.dataset_id != dataset.dataset_id:
        raise PlanningError(
            f"specification dataset_id {specification.dataset_id!r} "
            f"does not match loaded dataset {dataset.dataset_id!r}"
        )
    if specification.dataset_version != dataset.version:
        raise PlanningError(
            f"specification dataset_version {specification.dataset_version!r} "
            f"does not match loaded dataset {dataset.version!r}"
        )
    if specification.repetitions < 1:
        raise PlanningError("repetitions must be positive")
    cases = dataset.select(specification.case_ids)
    if not cases:
        raise PlanningError("experiment selection contains no dataset cases")
    missing_models = set(specification.model_ids) - model_fingerprints.keys()
    if missing_models:
        raise PlanningError(f"missing model fingerprints: {', '.join(sorted(missing_models))}")
    empty_fingerprints = [
        model_id for model_id in specification.model_ids if not model_fingerprints[model_id]
    ]
    if empty_fingerprints:
        raise PlanningError(f"empty model fingerprints: {', '.join(empty_fingerprints)}")

    incompatible_evaluators = sorted(
        {case.evaluator for case in cases} - set(specification.evaluators)
    )
    if incompatible_evaluators:
        raise PlanningError(
            "selected cases require evaluators not enabled in the specification: "
            + ", ".join(incompatible_evaluators)
        )

    baseline_count = (
        len(specification.model_ids)
        * len(cases)
        * len(specification.generation_configs)
        * specification.repetitions
    )
    if baseline_count > 1_000_000:
        raise PlanningBudgetError("planned inference count exceeds the absolute limit of 1000000")
    if baseline_count > specification.max_inference_count and not allow_over_budget:
        raise PlanningBudgetError(
            f"planned inference count is at least {baseline_count} and exceeds configured cap "
            f"{specification.max_inference_count}; rerun with explicit over-budget approval"
        )
    engine = MutationEngine()
    variants: dict[str, list[PromptVariant]] = {}
    skipped: list[SkippedMutation] = []
    for case in cases:
        baseline_seed = stable_seed(specification.seed, case.case_id, "baseline")
        case_variants = [
            PromptVariant(
                variant_id=prompt_variant_id(
                    case_id=case.case_id,
                    strategy="baseline",
                    prompt=case.baseline_prompt,
                    seed=baseline_seed,
                    parameters={},
                    meaning_preserving=True,
                ),
                case_id=case.case_id,
                strategy="baseline",
                prompt=case.baseline_prompt,
                seed=baseline_seed,
                parameters={},
                meaning_preserving=True,
            )
        ]
        for selection in specification.mutations:
            mutation_seed = stable_seed(specification.seed, case.case_id, selection.strategy)
            try:
                case_variants.append(engine.apply(case, selection, seed=mutation_seed))
            except MutationNotApplicableError as exc:
                skipped.append(SkippedMutation(case.case_id, selection.strategy, str(exc)))
        variants[case.case_id] = case_variants

    planned_count = (
        len(specification.model_ids)
        * sum(len(case_variants) for case_variants in variants.values())
        * len(specification.generation_configs)
        * specification.repetitions
    )
    if planned_count > 1_000_000:
        raise PlanningBudgetError("planned inference count exceeds the absolute limit of 1000000")
    if planned_count > specification.max_inference_count and not allow_over_budget:
        raise PlanningBudgetError(
            f"planned inference count {planned_count} exceeds configured cap "
            f"{specification.max_inference_count}; rerun with explicit over-budget approval"
        )
    dataset_fingerprint = dataset.fingerprint()
    specification_fingerprint = _fingerprint(specification)
    planned: list[tuple[str, str, DatasetCase, PromptVariant, GenerationSettings, int, int]] = []
    for model_id in specification.model_ids:
        for case in cases:
            for variant in variants[case.case_id]:
                for generation in specification.generation_configs:
                    for repetition in range(specification.repetitions):
                        task_seed = stable_seed(
                            specification.seed,
                            case.case_id,
                            _fingerprint(generation),
                            repetition,
                            "inference",
                        )
                        planned.append(
                            (
                                model_id,
                                model_fingerprints[model_id],
                                case,
                                variant,
                                generation,
                                repetition,
                                task_seed,
                            )
                        )

    tasks_by_model: dict[
        str, list[tuple[str, str, DatasetCase, PromptVariant, GenerationSettings, int, int]]
    ] = {model_id: [] for model_id in specification.model_ids}
    for item in planned:
        tasks_by_model[item[0]].append(item)
    model_order = list(specification.model_ids)
    random.Random(specification.seed).shuffle(model_order)
    ordered_plan: list[
        tuple[str, str, DatasetCase, PromptVariant, GenerationSettings, int, int]
    ] = []
    for model_id in model_order:
        model_tasks = tasks_by_model[model_id]
        random.Random(stable_seed(specification.seed, model_id, "task-order")).shuffle(model_tasks)
        ordered_plan.extend(model_tasks)
    planned = ordered_plan
    tasks: list[PlannedTask] = []
    for ordinal, (
        model_id,
        model_fingerprint,
        case,
        variant,
        generation,
        repetition,
        task_seed,
    ) in enumerate(planned):
        identity: dict[str, object] = {
            "specification": specification_fingerprint,
            "dataset_fingerprint": dataset_fingerprint,
            "model_id": model_id,
            "model_fingerprint": model_fingerprint,
            "case_id": case.case_id,
            "variant_id": variant.variant_id,
            "generation": generation.model_dump(mode="json"),
            "repetition": repetition,
            "seed": task_seed,
        }
        tasks.append(
            PlannedTask(
                task_id=_task_id(identity),
                ordinal=ordinal,
                model_id=model_id,
                model_fingerprint=model_fingerprint,
                case_id=case.case_id,
                variant=variant,
                generation=generation,
                repetition=repetition,
                seed=task_seed,
                evaluator=case.evaluator,
            )
        )

    estimated_seconds = (
        len(tasks) * estimated_seconds_per_inference
        if estimated_seconds_per_inference is not None
        else None
    )
    if (
        specification.execution_time_budget_seconds is not None
        and estimated_seconds is not None
        and estimated_seconds > specification.execution_time_budget_seconds
        and not allow_over_budget
    ):
        raise PlanningBudgetError(
            f"estimated runtime {estimated_seconds:.1f}s exceeds configured time budget "
            f"{specification.execution_time_budget_seconds:.1f}s; "
            "rerun with explicit over-budget approval"
        )
    return ExperimentPlan(
        specification_fingerprint=specification_fingerprint,
        dataset_fingerprint=dataset_fingerprint,
        mutation_engine_version=MUTATION_ENGINE_VERSION,
        evaluator_version=EVALUATOR_VERSION,
        tasks=tuple(tasks),
        skipped_mutations=tuple(skipped),
        estimated_runtime_seconds=estimated_seconds,
        runtime_estimate_source=(
            "historical measured mean" if estimated_seconds is not None else None
        ),
    )
