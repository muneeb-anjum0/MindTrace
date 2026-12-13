# Statistical methodology

MindTrace reports descriptive evaluation outcomes and matched comparisons. It
does not calculate a universal intelligence score or treat inference failures
as incorrect answers.

## Answer evaluation

Evaluators use task-specific curated criteria. Numeric answers are parsed as
finite decimals and compared with the configured non-negative tolerance;
multiple distinct numeric values, negated answers, and unresolved mentions
remain ambiguous rather than being scored as correct by substring matching.
For example, `18 - 9 = 9` is ambiguous because the evaluator does not parse
arithmetic workings; an isolated `9` is accepted for that case. This can
exclude correct reasoning from accuracy. Some paraphrased false-premise
rejections may also be ambiguous when they do not match the curated criteria.
Lexical alternatives must be curated in the dataset. Changes to evaluator
behavior increment the evaluator version recorded in new manifests.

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
With only two or a few cases, percentile bootstrap intervals can be degenerate
(for example, 1 to 1 when all observed outcomes are correct) and should not be
interpreted as certainty about performance on other cases.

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

## Methodology provenance and legacy records

New plans persist the mutation engine and intended evaluator versions. Each
completed evaluation records its actual evaluator version; attempts record the
version when evaluation begins. Manifests distinguish the planned version,
observed versions, unknown results, and mismatches. Workers refuse to resume
when planned methodology is unknown or incompatible, or prior evaluation
provenance is unknown or inconsistent with the installed evaluator. API replay
also rejects unknown, mixed, or incompatible methodology.

The provenance migration leaves pre-existing records unknown rather than
inferring versions from the installed package. Existing historical manifests
are retained in the database, but their methodology labels were generated at
manifest creation time and cannot establish what actually ran. Responses for
legacy manifests therefore mask those unverified labels. Historical results are
not re-evaluated or rewritten. Experiments with unknown provenance cannot be
resumed or replayed under a claim of methodological equivalence.

## Curated paraphrases and methodology 1.2

Mutation engine 1.1 labeled prompt wrappers as paraphrases even though they
retained the original question. Starting with 1.2.0, `paraphrasing` requires
explicit `case_id` and `text` parameters containing a separately curated
replacement question. A replacement identical to the baseline is rejected;
other cases are recorded as skipped. The researcher must independently verify
that the supplied text preserves the case's meaning and answer. The optional
legacy `style` parameter is a label only and does not transform the supplied
text. Results from version 1.1 retain their original stored prompts and labels;
they are not evidence of paraphrase robustness.

Evaluator 1.2.0 treats an accepted answer followed by a conflicting explicit
answer as ambiguous. New successful task completions clear prior task-level
errors while preserving failed attempt records. Earlier persisted task-level
errors and historical evaluation results are not rewritten. Runs created with
incompatible evaluator or mutation versions cannot be resumed or replayed by
the current runtime. Idempotent retries whose original mutation methodology is
incompatible return a conflict rather than reconstructing a different plan.
Analysis requires an observation for each planned task, including tasks without
an evaluation, to prevent missing tasks from inflating group coverage.
