import pytest

from mindtrace.experiments.evaluation import EvaluationOutcome
from mindtrace.experiments.statistics import (
    EvaluationObservation,
    analyze,
    wilson_interval,
)


def _observation(
    strategy: str,
    case_id: str,
    outcome: EvaluationOutcome | None,
    *,
    duration: float | None = None,
    error_class: str | None = None,
) -> EvaluationObservation:
    return EvaluationObservation(
        model_id="model-a",
        case_id=case_id,
        category="factual_knowledge",
        strategy=strategy,
        repetition=0,
        generation_fingerprint="gen-a",
        outcome=outcome,
        duration_seconds=duration,
        throughput_tokens_per_second=10.0 if duration is not None else None,
        error_class=error_class,
    )


def test_wilson_interval_handles_empty_and_boundary_samples() -> None:
    assert wilson_interval(0, 0) is None
    interval = wilson_interval(0, 10)
    assert interval is not None
    assert interval[0] == 0
    assert interval[1] > 0
    interval = wilson_interval(10, 10)
    assert interval is not None
    assert interval[0] == pytest.approx(0.7224672001)
    assert interval[1] == pytest.approx(1.0)


def test_reports_measured_coverage_error_counts_and_paired_comparisons() -> None:
    observations = [
        _observation("baseline", "case-1", EvaluationOutcome.CORRECT, duration=1.0),
        _observation("paraphrasing", "case-1", EvaluationOutcome.INCORRECT, duration=2.0),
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
    assert comparison.accuracy_delta == -1.0
    assert comparison.degradation == 1.0
    assert comparison.baseline_correct_strategy_incorrect == 1
    assert comparison.baseline_incorrect_strategy_correct == 0
    assert comparison.mcnemar_exact_p_value == 1.0


def test_paired_statistics_reject_duplicate_task_observations() -> None:
    observations = [
        _observation("baseline", "case-1", EvaluationOutcome.CORRECT),
        _observation("baseline", "case-1", EvaluationOutcome.CORRECT),
    ]

    with pytest.raises(ValueError, match="duplicate paired observation"):
        analyze(observations, planned_count=2)
