from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from math import sqrt

import numpy as np
from scipy.stats import binomtest  # type: ignore[import-untyped]

from mindtrace.experiments.evaluation import EvaluationOutcome

CONFIDENCE_LEVEL = 0.95
WILSON_Z_95 = 1.959963984540054


@dataclass(frozen=True)
class EvaluationObservation:
    model_id: str
    case_id: str
    category: str
    strategy: str
    repetition: int
    generation_fingerprint: str
    outcome: EvaluationOutcome | None
    duration_seconds: float | None = None
    throughput_tokens_per_second: float | None = None
    error_class: str | None = None


@dataclass(frozen=True)
class MetricSummary:
    planned: int
    evaluated: int
    completed: int
    correct: int
    incorrect: int
    ambiguous: int
    unparseable: int
    unsupported: int
    errors: int
    accuracy: float | None
    accuracy_ci_lower: float | None
    accuracy_ci_upper: float | None
    coverage: float | None
    mean_duration_seconds: float | None
    p95_duration_seconds: float | None
    mean_throughput_tokens_per_second: float | None


@dataclass(frozen=True)
class PairedComparison:
    model_id: str
    category: str
    strategy: str
    matched_pairs: int
    baseline_accuracy: float | None
    baseline_ci_lower: float | None
    baseline_ci_upper: float | None
    strategy_accuracy: float | None
    strategy_ci_lower: float | None
    strategy_ci_upper: float | None
    accuracy_delta: float | None
    degradation: float | None
    baseline_correct_strategy_incorrect: int
    baseline_incorrect_strategy_correct: int
    mcnemar_exact_p_value: float | None


@dataclass(frozen=True)
class AnalysisReport:
    confidence_level: float
    groups: dict[str, MetricSummary]
    paired_comparisons: tuple[PairedComparison, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "confidence_level": self.confidence_level,
            "groups": {key: asdict(value) for key, value in sorted(self.groups.items())},
            "paired_comparisons": [asdict(comparison) for comparison in self.paired_comparisons],
        }


def wilson_interval(successes: int, trials: int) -> tuple[float, float] | None:
    if trials <= 0:
        return None
    if successes < 0 or successes > trials:
        raise ValueError("successes must be between zero and trials")
    proportion = successes / trials
    z_squared = WILSON_Z_95**2
    denominator = 1 + z_squared / trials
    center = (proportion + z_squared / (2 * trials)) / denominator
    margin = (
        WILSON_Z_95
        * sqrt(proportion * (1 - proportion) / trials + z_squared / (4 * trials**2))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def analyze(observations: list[EvaluationObservation], planned_count: int) -> AnalysisReport:
    if planned_count < len(observations):
        raise ValueError("planned_count cannot be less than the supplied observations")
    grouped: dict[tuple[str, str, str], list[EvaluationObservation]] = defaultdict(list)
    for observation in observations:
        grouped[(observation.model_id, observation.category, observation.strategy)].append(
            observation
        )
    summaries = {
        f"{model_id}/{category}/{strategy}": _summarize(items, len(items))
        for (model_id, category, strategy), items in sorted(grouped.items())
    }
    comparisons = _paired_comparisons(observations)
    return AnalysisReport(
        confidence_level=CONFIDENCE_LEVEL,
        groups=summaries,
        paired_comparisons=tuple(comparisons),
    )


def _summarize(
    observations: list[EvaluationObservation],
    planned: int,
) -> MetricSummary:
    counts = {outcome: 0 for outcome in EvaluationOutcome}
    for observation in observations:
        if observation.outcome is not None:
            counts[observation.outcome] += 1
    evaluated = sum(counts.values())
    completed = counts[EvaluationOutcome.CORRECT] + counts[EvaluationOutcome.INCORRECT]
    correct = counts[EvaluationOutcome.CORRECT]
    interval = wilson_interval(correct, completed)
    durations = [
        observation.duration_seconds
        for observation in observations
        if observation.duration_seconds is not None
    ]
    throughputs = [
        observation.throughput_tokens_per_second
        for observation in observations
        if observation.throughput_tokens_per_second is not None
    ]
    return MetricSummary(
        planned=planned,
        evaluated=evaluated,
        completed=completed,
        correct=correct,
        incorrect=counts[EvaluationOutcome.INCORRECT],
        ambiguous=counts[EvaluationOutcome.AMBIGUOUS],
        unparseable=counts[EvaluationOutcome.UNPARSEABLE],
        unsupported=counts[EvaluationOutcome.UNSUPPORTED],
        errors=sum(observation.error_class is not None for observation in observations),
        accuracy=correct / completed if completed else None,
        accuracy_ci_lower=max(0.0, interval[0]) if interval else None,
        accuracy_ci_upper=min(1.0, interval[1]) if interval else None,
        coverage=evaluated / planned if planned else None,
        mean_duration_seconds=float(np.mean(durations)) if durations else None,
        p95_duration_seconds=float(np.quantile(durations, 0.95)) if durations else None,
        mean_throughput_tokens_per_second=(float(np.mean(throughputs)) if throughputs else None),
    )


def _paired_comparisons(
    observations: list[EvaluationObservation],
) -> list[PairedComparison]:
    records: dict[tuple[str, str, int, str], dict[str, EvaluationOutcome | None]] = defaultdict(
        dict
    )
    for observation in observations:
        identity = (
            observation.model_id,
            observation.case_id,
            observation.repetition,
            observation.generation_fingerprint,
        )
        if observation.strategy in records[identity]:
            raise ValueError(
                f"duplicate paired observation for {identity} / {observation.strategy}"
            )
        records[identity][observation.strategy] = observation.outcome

    grouped_pairs: dict[
        tuple[str, str, str],
        list[tuple[bool, bool]],
    ] = defaultdict(list)
    categories = {
        (
            observation.model_id,
            observation.case_id,
            observation.repetition,
            observation.generation_fingerprint,
        ): observation.category
        for observation in observations
    }
    for identity, results in records.items():
        model_id, _case_id, _repetition, _generation = identity
        category = categories[identity]
        baseline = results.get("baseline")
        if baseline not in {EvaluationOutcome.CORRECT, EvaluationOutcome.INCORRECT}:
            continue
        for strategy, outcome in results.items():
            if strategy == "baseline" or outcome not in {
                EvaluationOutcome.CORRECT,
                EvaluationOutcome.INCORRECT,
            }:
                continue
            grouped_pairs[(model_id, category, strategy)].append(
                (baseline == EvaluationOutcome.CORRECT, outcome == EvaluationOutcome.CORRECT)
            )

    comparisons: list[PairedComparison] = []
    for (model_id, category, strategy), pairs in sorted(grouped_pairs.items()):
        baseline_correct = sum(baseline for baseline, _ in pairs)
        strategy_correct = sum(variant for _, variant in pairs)
        baseline_interval = wilson_interval(baseline_correct, len(pairs))
        strategy_interval = wilson_interval(strategy_correct, len(pairs))
        discordant_loss = sum(baseline and not variant for baseline, variant in pairs)
        discordant_gain = sum(not baseline and variant for baseline, variant in pairs)
        discordant = discordant_loss + discordant_gain
        p_value = (
            float(binomtest(discordant_gain, discordant, 0.5, alternative="two-sided").pvalue)
            if discordant
            else 1.0
        )
        baseline_accuracy = baseline_correct / len(pairs)
        variant_accuracy = strategy_correct / len(pairs)
        delta = variant_accuracy - baseline_accuracy
        comparisons.append(
            PairedComparison(
                model_id=model_id,
                category=category,
                strategy=strategy,
                matched_pairs=len(pairs),
                baseline_accuracy=baseline_accuracy,
                baseline_ci_lower=baseline_interval[0] if baseline_interval else None,
                baseline_ci_upper=baseline_interval[1] if baseline_interval else None,
                strategy_accuracy=variant_accuracy,
                strategy_ci_lower=strategy_interval[0] if strategy_interval else None,
                strategy_ci_upper=strategy_interval[1] if strategy_interval else None,
                accuracy_delta=delta,
                degradation=-delta,
                baseline_correct_strategy_incorrect=discordant_loss,
                baseline_incorrect_strategy_correct=discordant_gain,
                mcnemar_exact_p_value=p_value,
            )
        )
    return comparisons
