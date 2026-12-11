# Statistical methodology

MindTrace reports descriptive evaluation outcomes and matched comparisons. It
does not calculate a universal intelligence score or treat inference failures
as incorrect answers.

## Outcomes and denominators

Each task has one evaluator outcome: `correct`, `incorrect`, `ambiguous`,
`unparseable`, or `unsupported`. Inference errors have no evaluation outcome
and are counted separately.

- Accuracy uses only `correct` and `incorrect` outcomes.
- Evaluation coverage is the count of tasks with any evaluator outcome divided
  by planned tasks.
- Ambiguous, unparseable, unsupported, and failed tasks are excluded from the
  accuracy denominator and remain visible in their own counts.
- Accuracy is the unweighted mean of per-case accuracy. Within each case,
  binary results from repetitions and generation settings are averaged first.
  Cases therefore receive equal weight regardless of their repetition count.
- Duration and throughput summaries use measured, available telemetry only.

## Uncertainty and paired comparisons

The independent sampling unit is the dataset case, not an individual
generation. The reported two-sided 95% percentile interval resamples case-level
scores with replacement (2,000 bootstrap replicates). The random stream is
derived from a stable digest of the comparison key. An interval is `null` when
fewer than two cases contribute; a one-case interval would imply unsupported
precision.

Baseline-versus-mutation comparisons are matched on model, case, repetition,
generation fingerprint, and inference seed. Cross-model comparisons are
matched on case, category, strategy, meaning-preservation classification,
repetition, generation fingerprint, and seed. Only pairs with both outcomes
binary contribute. Repetitions and generation configurations are aggregated
within each case before estimating a difference or counting a directional win.
Cross-model comparisons require common seeds in the planned schedule; this
improves pairing but does not guarantee identical GPU-generated responses.
Observations without a recorded seed are excluded from paired inferential
comparisons.

The exact two-sided sign test uses contributing case-level differences, ignores
ties, and tests whether wins and losses are equally likely among non-tied
cases. Its p-value is `null` when every matched case is tied or excluded. It
does not treat repeated observations as independent. Holm
step-down adjustment is applied to all valid sign-test p-values reported
together for an experiment, including mutation and cross-model comparisons.
Both raw and adjusted p-values are reported; statistical significance is not
inferred from interval overlap.

## Interpretation limits

Case-cluster bootstrap intervals and exact sign tests can be weak or
uninformative with small case counts. The interval is a percentile bootstrap,
not a guarantee of nominal coverage for every dataset. The sign test detects a
directional case-level tendency but does not quantify all distributional
changes. Results depend on curated dataset content, evaluator validity,
matching coverage, and the selected local models and settings. Report matched
case counts, coverage, exclusions, mutation semantics, and uncertainty with
every interpretation.

Meaning-preserving paraphrase/formatting interventions and
meaning-changing/pressure interventions are labeled separately. They answer
different questions and should not be pooled into one causal estimate.
