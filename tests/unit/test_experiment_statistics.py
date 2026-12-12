import pytest

from mindtrace.experiments.evaluation import EvaluationOutcome
from mindtrace.experiments.statistics import (
    EvaluationObservation,
    analyze,
)


def _observation(
    strategy: str,
    case_id: str,
    outcome: EvaluationOutcome | None,
    *,
    model_id: str = "model-a",
    repetition: int = 0,
    generation_fingerprint: str = "gen-a",
    seed: int | None = None,
    meaning_preserving: bool = True,
    duration: float | None = None,
    error_class: str | None = None,
) -> EvaluationObservation:
    return EvaluationObservation(
        model_id=model_id,
        case_id=case_id,
        category="factual_knowledge",
        strategy=strategy,
        repetition=repetition,
        generation_fingerprint=generation_fingerprint,
        outcome=outcome,
        duration_seconds=duration,
        throughput_tokens_per_second=10.0 if duration is not None else None,
        error_class=error_class,
        seed=seed,
        meaning_preserving=meaning_preserving,
    )


def test_reports_measured_coverage_error_counts_and_paired_comparisons() -> None:
    observations = [
        _observation("baseline", "case-1", EvaluationOutcome.CORRECT, seed=1, duration=1.0),
        _observation("paraphrasing", "case-1", EvaluationOutcome.INCORRECT, seed=1, duration=2.0),
        _observation("baseline", "case-2", EvaluationOutcome.AMBIGUOUS),
        _observation("paraphrasing", "case-2", EvaluationOutcome.CORRECT, duration=1.5),
        _observation("baseline", "case-3", None, error_class="InferenceError"),
    ]

    report = analyze(observations, planned_count=5)

    baseline = report.groups["model-a/factual_knowledge/baseline"]
    assert baseline.planned == 3
    assert baseline.evaluated == 2
    assert baseline.correct == 1
    assert baseline.ambiguous == 1
    assert baseline.errors == 1
    assert baseline.coverage == pytest.approx(2 / 3)
    assert baseline.mean_duration_seconds == 1.0
    assert baseline.mean_throughput_tokens_per_second == 10.0
    comparison = report.paired_comparisons[0]
    assert comparison.matched_pairs == 1
    assert comparison.matched_cases == 1
    assert comparison.accuracy_delta == -1.0
    assert comparison.degradation == 1.0
    assert comparison.baseline_better_cases == 1
    assert comparison.strategy_better_cases == 0
    assert comparison.exact_sign_test_p_value == 1.0


def test_statistics_require_an_observation_for_every_planned_task() -> None:
    observations = [_observation("baseline", "case-1", EvaluationOutcome.CORRECT)]

    with pytest.raises(ValueError, match="each planned task must have an observation"):
        analyze(observations, planned_count=2)


def test_paired_statistics_reject_duplicate_task_observations() -> None:
    observations = [
        _observation("baseline", "case-1", EvaluationOutcome.CORRECT),
        _observation("baseline", "case-1", EvaluationOutcome.CORRECT),
    ]

    with pytest.raises(ValueError, match="duplicate paired observation"):
        analyze(observations, planned_count=2)


def test_repetitions_are_clustered_by_case_for_accuracy_and_paired_tests() -> None:
    observations = []
    for repetition in range(10):
        observations.extend(
            [
                _observation(
                    "baseline",
                    "case-1",
                    EvaluationOutcome.CORRECT,
                    repetition=repetition,
                    seed=10,
                ),
                _observation(
                    "paraphrasing",
                    "case-1",
                    EvaluationOutcome.INCORRECT,
                    repetition=repetition,
                    seed=10,
                ),
            ]
        )
    observations.extend(
        [
            _observation("baseline", "case-2", EvaluationOutcome.INCORRECT, seed=20),
            _observation("paraphrasing", "case-2", EvaluationOutcome.CORRECT, seed=20),
        ]
    )

    report = analyze(observations, planned_count=len(observations))

    baseline = report.groups["model-a/factual_knowledge/baseline"]
    assert baseline.accuracy == 0.5
    comparison = report.paired_comparisons[0]
    assert comparison.matched_pairs == 11
    assert comparison.matched_cases == 2
    assert comparison.accuracy_delta == 0
    assert comparison.exact_sign_test_p_value == 1.0
    assert report.interval_method.startswith("95% percentile bootstrap")


def test_reports_matched_case_level_comparisons_between_models() -> None:
    observations = [
        _observation(
            "baseline",
            "case-1",
            EvaluationOutcome.CORRECT,
            model_id="model-a",
            seed=4,
        ),
        _observation(
            "baseline",
            "case-1",
            EvaluationOutcome.INCORRECT,
            model_id="model-b",
            seed=4,
        ),
        _observation(
            "baseline",
            "case-2",
            EvaluationOutcome.INCORRECT,
            model_id="model-a",
            seed=5,
        ),
        _observation(
            "baseline",
            "case-2",
            EvaluationOutcome.CORRECT,
            model_id="model-b",
            seed=5,
        ),
    ]

    report = analyze(observations, planned_count=4)

    assert len(report.model_comparisons) == 1
    comparison = report.model_comparisons[0]
    assert (comparison.model_a, comparison.model_b) == ("model-a", "model-b")
    assert comparison.matched_pairs == 2
    assert comparison.matched_cases == 2
    assert comparison.accuracy_delta == 0
    assert comparison.exact_sign_test_p_value == 1.0


def test_reports_meaning_changing_interventions_separately() -> None:
    observations = [
        _observation("baseline", "case-1", EvaluationOutcome.CORRECT, seed=1),
        _observation(
            "leading_questions",
            "case-1",
            EvaluationOutcome.INCORRECT,
            seed=1,
            meaning_preserving=False,
        ),
    ]

    report = analyze(observations, planned_count=2)

    assert report.groups["model-a/factual_knowledge/leading_questions"].meaning_preserving is False
    assert report.paired_comparisons[0].meaning_preserving is False


def test_cross_model_comparisons_exclude_unmatched_seeds() -> None:
    observations = [
        _observation(
            "baseline",
            "case-1",
            EvaluationOutcome.CORRECT,
            model_id="model-a",
            seed=1,
        ),
        _observation(
            "baseline",
            "case-1",
            EvaluationOutcome.INCORRECT,
            model_id="model-b",
            seed=2,
        ),
    ]

    report = analyze(observations, planned_count=2)

    assert report.model_comparisons == ()


def test_cross_model_comparisons_require_recorded_seeds() -> None:
    observations = [
        _observation(
            "baseline",
            "case-1",
            EvaluationOutcome.CORRECT,
            model_id="model-a",
        ),
        _observation(
            "baseline",
            "case-1",
            EvaluationOutcome.INCORRECT,
            model_id="model-b",
        ),
    ]

    report = analyze(observations, planned_count=2)

    assert report.model_comparisons == ()


def test_holm_adjustment_covers_mutation_and_model_comparison_tests() -> None:
    observations = []
    strategy_outcomes = {
        "strategy-a": [EvaluationOutcome.INCORRECT] * 4,
        "strategy-b": [
            EvaluationOutcome.INCORRECT,
            EvaluationOutcome.INCORRECT,
            EvaluationOutcome.INCORRECT,
            EvaluationOutcome.CORRECT,
        ],
        "strategy-c": [
            EvaluationOutcome.INCORRECT,
            EvaluationOutcome.INCORRECT,
            EvaluationOutcome.CORRECT,
            EvaluationOutcome.CORRECT,
        ],
    }
    for index in range(4):
        case_id = f"case-{index}"
        seed = index + 1
        observations.extend(
            [
                _observation(
                    "baseline",
                    case_id,
                    EvaluationOutcome.CORRECT,
                    seed=seed,
                    model_id="model-a",
                ),
                _observation(
                    "baseline",
                    case_id,
                    EvaluationOutcome.INCORRECT,
                    seed=seed,
                    model_id="model-b",
                ),
                *[
                    _observation(
                        strategy,
                        case_id,
                        outcomes[index],
                        seed=seed,
                        model_id="model-a",
                    )
                    for strategy, outcomes in strategy_outcomes.items()
                ],
            ]
        )

    report = analyze(observations, planned_count=len(observations))

    mutation = {item.strategy: item for item in report.paired_comparisons}
    model_comparison = report.model_comparisons[0]
    assert mutation["strategy-a"].exact_sign_test_p_value == 0.125
    assert mutation["strategy-a"].holm_adjusted_p_value == 0.5
    assert model_comparison.exact_sign_test_p_value == 0.125
    assert model_comparison.holm_adjusted_p_value == 0.5
