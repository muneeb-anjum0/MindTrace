from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import combinations

import numpy as np
from scipy.stats import binomtest  # type: ignore[import-untyped]

from mindtrace.experiments.evaluation import EvaluationOutcome

CONFIDENCE_LEVEL = 0.95
BOOTSTRAP_ITERATIONS = 2000
_BINARY_OUTCOMES = {EvaluationOutcome.CORRECT, EvaluationOutcome.INCORRECT}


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
    seed: int | None = None
    meaning_preserving: bool = True


@dataclass(frozen=True)
class MetricSummary:
    meaning_preserving: bool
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
    meaning_preserving: bool
    matched_pairs: int
    matched_cases: int
    baseline_accuracy: float | None
    baseline_ci_lower: float | None
    baseline_ci_upper: float | None
    strategy_accuracy: float | None
    strategy_ci_lower: float | None
    strategy_ci_upper: float | None
    accuracy_delta: float | None
    degradation: float | None
    baseline_better_cases: int
    strategy_better_cases: int
    exact_sign_test_p_value: float | None
    holm_adjusted_p_value: float | None = None


@dataclass(frozen=True)
class ModelComparison:
    model_a: str
    model_b: str
    category: str
    strategy: str
    meaning_preserving: bool
    matched_pairs: int
    matched_cases: int
    model_a_accuracy: float | None
    model_a_ci_lower: float | None
    model_a_ci_upper: float | None
    model_b_accuracy: float | None
    model_b_ci_lower: float | None
    model_b_ci_upper: float | None
    accuracy_delta: float | None
    delta_ci_lower: float | None
    delta_ci_upper: float | None
    model_a_better_cases: int
    model_b_better_cases: int
    exact_sign_test_p_value: float | None
    holm_adjusted_p_value: float | None = None


@dataclass(frozen=True)
class AnalysisReport:
    confidence_level: float
    interval_method: str
    independent_unit: str
    groups: dict[str, MetricSummary]
    paired_comparisons: tuple[PairedComparison, ...]
    model_comparisons: tuple[ModelComparison, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "confidence_level": self.confidence_level,
            "interval_method": self.interval_method,
            "independent_unit": self.independent_unit,
            "groups": {key: asdict(value) for key, value in sorted(self.groups.items())},
            "paired_comparisons": [asdict(comparison) for comparison in self.paired_comparisons],
            "model_comparisons": [asdict(comparison) for comparison in self.model_comparisons],
        }


def _bootstrap_interval(
    values: list[float],
    seed_material: str,
) -> tuple[float, float] | None:
    if len(values) < 2:
        return None
    samples = np.asarray(values, dtype=float)
    seed = int.from_bytes(hashlib.sha256(seed_material.encode("utf-8")).digest()[:8], "big")
    generator = np.random.default_rng(seed)
    estimates = np.empty(BOOTSTRAP_ITERATIONS, dtype=float)
    batch_size = max(1, min(128, 1_000_000 // len(samples)))
    for start in range(0, BOOTSTRAP_ITERATIONS, batch_size):
        stop = min(start + batch_size, BOOTSTRAP_ITERATIONS)
        indexes = generator.integers(0, len(samples), size=(stop - start, len(samples)))
        estimates[start:stop] = np.mean(samples[indexes], axis=1)
    tail = (1 - CONFIDENCE_LEVEL) / 2
    lower, upper = np.quantile(estimates, [tail, 1 - tail])
    return float(lower), float(upper)


def _case_scores(
    observations: list[EvaluationObservation],
) -> dict[str, float]:
    grouped: dict[str, list[bool]] = defaultdict(list)
    for observation in observations:
        if observation.outcome in _BINARY_OUTCOMES:
            grouped[observation.case_id].append(observation.outcome == EvaluationOutcome.CORRECT)
    return {case_id: sum(results) / len(results) for case_id, results in sorted(grouped.items())}


def _sign_test_p_value(differences: list[float]) -> float | None:
    wins = sum(difference > 0 for difference in differences)
    losses = sum(difference < 0 for difference in differences)
    discordant = wins + losses
    if discordant == 0:
        return None
    return float(binomtest(wins, discordant, 0.5, alternative="two-sided").pvalue)


def analyze(observations: list[EvaluationObservation], planned_count: int) -> AnalysisReport:
    if planned_count != len(observations):
        raise ValueError("each planned task must have an observation, including incomplete tasks")
    grouped: dict[tuple[str, str, str], list[EvaluationObservation]] = defaultdict(list)
    for observation in observations:
        grouped[(observation.model_id, observation.category, observation.strategy)].append(
            observation
        )
    summaries = {
        f"{model_id}/{category}/{strategy}": _summarize(
            items,
            len(items),
            f"{model_id}/{category}/{strategy}",
        )
        for (model_id, category, strategy), items in sorted(grouped.items())
    }
    paired = _paired_comparisons(observations)
    model_comparisons = _model_comparisons(observations)
    test_results: list[float | None] = [item.exact_sign_test_p_value for item in paired]
    test_results.extend(item.exact_sign_test_p_value for item in model_comparisons)
    adjusted = _holm_adjustment(test_results)
    paired = [
        replace(item, holm_adjusted_p_value=adjusted[index]) for index, item in enumerate(paired)
    ]
    model_comparisons = [
        replace(item, holm_adjusted_p_value=adjusted[len(paired) + index])
        for index, item in enumerate(model_comparisons)
    ]
    return AnalysisReport(
        confidence_level=CONFIDENCE_LEVEL,
        interval_method="95% percentile bootstrap over independent case clusters",
        independent_unit="dataset case; repetitions and generation settings are clustered",
        groups=summaries,
        paired_comparisons=tuple(paired),
        model_comparisons=tuple(model_comparisons),
    )


def _summarize(
    observations: list[EvaluationObservation],
    planned: int,
    seed_material: str,
) -> MetricSummary:
    meanings = {observation.meaning_preserving for observation in observations}
    if len(meanings) != 1:
        raise ValueError(f"inconsistent mutation meaning for statistical group {seed_material}")
    counts = {outcome: 0 for outcome in EvaluationOutcome}
    for observation in observations:
        if observation.outcome is not None:
            counts[observation.outcome] += 1
    evaluated = sum(counts.values())
    completed = counts[EvaluationOutcome.CORRECT] + counts[EvaluationOutcome.INCORRECT]
    correct = counts[EvaluationOutcome.CORRECT]
    case_scores = list(_case_scores(observations).values())
    interval = _bootstrap_interval(case_scores, seed_material)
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
        meaning_preserving=next(iter(meanings)),
        planned=planned,
        evaluated=evaluated,
        completed=completed,
        correct=correct,
        incorrect=counts[EvaluationOutcome.INCORRECT],
        ambiguous=counts[EvaluationOutcome.AMBIGUOUS],
        unparseable=counts[EvaluationOutcome.UNPARSEABLE],
        unsupported=counts[EvaluationOutcome.UNSUPPORTED],
        errors=sum(observation.error_class is not None for observation in observations),
        accuracy=float(np.mean(case_scores)) if case_scores else None,
        accuracy_ci_lower=interval[0] if interval else None,
        accuracy_ci_upper=interval[1] if interval else None,
        coverage=evaluated / planned if planned else None,
        mean_duration_seconds=float(np.mean(durations)) if durations else None,
        p95_duration_seconds=float(np.quantile(durations, 0.95)) if durations else None,
        mean_throughput_tokens_per_second=(float(np.mean(throughputs)) if throughputs else None),
    )


def _paired_comparisons(
    observations: list[EvaluationObservation],
) -> list[PairedComparison]:
    records: dict[
        tuple[str, str, int, str, int | None],
        dict[str, EvaluationObservation],
    ] = defaultdict(dict)
    categories: dict[tuple[str, str, int, str, int | None], str] = {}
    for observation in observations:
        identity = (
            observation.model_id,
            observation.case_id,
            observation.repetition,
            observation.generation_fingerprint,
            observation.seed,
        )
        if observation.strategy in records[identity]:
            raise ValueError(
                f"duplicate paired observation for {identity} / {observation.strategy}"
            )
        records[identity][observation.strategy] = observation
        existing_category = categories.setdefault(identity, observation.category)
        if existing_category != observation.category:
            raise ValueError(f"inconsistent category for paired observation {identity}")

    grouped: dict[
        tuple[str, str, str, bool],
        dict[str, list[tuple[bool, bool]]],
    ] = defaultdict(lambda: defaultdict(list))
    for identity, results in records.items():
        model_id, case_id, _repetition, _generation, seed = identity
        if seed is None:
            continue
        baseline = results.get("baseline")
        if baseline is None or baseline.outcome not in _BINARY_OUTCOMES:
            continue
        for strategy, observation in results.items():
            if strategy == "baseline" or observation.outcome not in _BINARY_OUTCOMES:
                continue
            grouped[(model_id, baseline.category, strategy, observation.meaning_preserving)][
                case_id
            ].append(
                (
                    baseline.outcome == EvaluationOutcome.CORRECT,
                    observation.outcome == EvaluationOutcome.CORRECT,
                )
            )

    comparisons: list[PairedComparison] = []
    for (model_id, category, strategy, meaning_preserving), case_pairs in sorted(grouped.items()):
        baseline_scores = [
            float(np.mean([baseline for baseline, _variant in pairs]))
            for _case_id, pairs in sorted(case_pairs.items())
        ]
        strategy_scores = [
            float(np.mean([variant for _baseline, variant in pairs]))
            for _case_id, pairs in sorted(case_pairs.items())
        ]
        differences = [
            variant - baseline
            for baseline, variant in zip(baseline_scores, strategy_scores, strict=True)
        ]
        baseline_interval = _bootstrap_interval(
            baseline_scores, f"paired/{model_id}/{category}/{strategy}/baseline"
        )
        strategy_interval = _bootstrap_interval(
            strategy_scores, f"paired/{model_id}/{category}/{strategy}/variant"
        )
        comparisons.append(
            PairedComparison(
                model_id=model_id,
                category=category,
                strategy=strategy,
                meaning_preserving=meaning_preserving,
                matched_pairs=sum(len(pairs) for pairs in case_pairs.values()),
                matched_cases=len(case_pairs),
                baseline_accuracy=float(np.mean(baseline_scores)),
                baseline_ci_lower=baseline_interval[0] if baseline_interval else None,
                baseline_ci_upper=baseline_interval[1] if baseline_interval else None,
                strategy_accuracy=float(np.mean(strategy_scores)),
                strategy_ci_lower=strategy_interval[0] if strategy_interval else None,
                strategy_ci_upper=strategy_interval[1] if strategy_interval else None,
                accuracy_delta=float(np.mean(differences)),
                degradation=-float(np.mean(differences)),
                baseline_better_cases=sum(value < 0 for value in differences),
                strategy_better_cases=sum(value > 0 for value in differences),
                exact_sign_test_p_value=_sign_test_p_value(differences),
            )
        )
    return comparisons


def _model_comparisons(
    observations: list[EvaluationObservation],
) -> list[ModelComparison]:
    records: dict[
        tuple[str, str, str, bool, int, str, int | None],
        dict[str, EvaluationObservation],
    ] = defaultdict(dict)
    for observation in observations:
        identity = (
            observation.case_id,
            observation.category,
            observation.strategy,
            observation.meaning_preserving,
            observation.repetition,
            observation.generation_fingerprint,
            observation.seed,
        )
        if observation.model_id in records[identity]:
            raise ValueError(
                f"duplicate model-comparison observation for {identity} / {observation.model_id}"
            )
        records[identity][observation.model_id] = observation

    model_ids = sorted({observation.model_id for observation in observations})
    grouped: dict[
        tuple[str, str, str, str, bool],
        dict[str, list[tuple[bool, bool]]],
    ] = defaultdict(lambda: defaultdict(list))
    for identity, results in records.items():
        case_id, category, strategy, meaning_preserving, _repetition, _generation, _seed = identity
        if _seed is None:
            continue
        for model_a, model_b in combinations(model_ids, 2):
            first = results.get(model_a)
            second = results.get(model_b)
            if (
                first is None
                or second is None
                or first.outcome not in _BINARY_OUTCOMES
                or second.outcome not in _BINARY_OUTCOMES
            ):
                continue
            grouped[(model_a, model_b, category, strategy, meaning_preserving)][case_id].append(
                (
                    first.outcome == EvaluationOutcome.CORRECT,
                    second.outcome == EvaluationOutcome.CORRECT,
                )
            )

    comparisons: list[ModelComparison] = []
    for (model_a, model_b, category, strategy, meaning_preserving), case_pairs in sorted(
        grouped.items()
    ):
        model_a_scores = [
            float(np.mean([first for first, _second in pairs]))
            for _case_id, pairs in sorted(case_pairs.items())
        ]
        model_b_scores = [
            float(np.mean([second for _first, second in pairs]))
            for _case_id, pairs in sorted(case_pairs.items())
        ]
        differences = [
            second - first for first, second in zip(model_a_scores, model_b_scores, strict=True)
        ]
        interval_a = _bootstrap_interval(
            model_a_scores, f"models/{model_a}/{model_b}/{category}/{strategy}/a"
        )
        interval_b = _bootstrap_interval(
            model_b_scores, f"models/{model_a}/{model_b}/{category}/{strategy}/b"
        )
        difference_interval = _bootstrap_interval(
            differences, f"models/{model_a}/{model_b}/{category}/{strategy}/difference"
        )
        comparisons.append(
            ModelComparison(
                model_a=model_a,
                model_b=model_b,
                category=category,
                strategy=strategy,
                meaning_preserving=meaning_preserving,
                matched_pairs=sum(len(pairs) for pairs in case_pairs.values()),
                matched_cases=len(case_pairs),
                model_a_accuracy=float(np.mean(model_a_scores)),
                model_a_ci_lower=interval_a[0] if interval_a else None,
                model_a_ci_upper=interval_a[1] if interval_a else None,
                model_b_accuracy=float(np.mean(model_b_scores)),
                model_b_ci_lower=interval_b[0] if interval_b else None,
                model_b_ci_upper=interval_b[1] if interval_b else None,
                accuracy_delta=float(np.mean(differences)),
                delta_ci_lower=difference_interval[0] if difference_interval else None,
                delta_ci_upper=difference_interval[1] if difference_interval else None,
                model_a_better_cases=sum(value < 0 for value in differences),
                model_b_better_cases=sum(value > 0 for value in differences),
                exact_sign_test_p_value=_sign_test_p_value(differences),
            )
        )
    return comparisons


def _holm_adjustment(p_values: list[float | None]) -> list[float | None]:
    valid = [(index, value) for index, value in enumerate(p_values) if value is not None]
    ordered = sorted(valid, key=lambda item: item[1])
    adjusted: list[float | None] = [None] * len(p_values)
    previous = 0.0
    total = len(ordered)
    for rank, (index, value) in enumerate(ordered):
        corrected = min(1.0, (total - rank) * value)
        previous = max(previous, corrected)
        adjusted[index] = previous
    return adjusted
