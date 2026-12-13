# Dashboard screenshots

These are historical captures of the real dashboard and a small local experiment. They illustrate available controls and recorded outcomes, not a benchmark or evidence of general model quality. Identifiers are experiment and model IDs. For the statistical definitions and limitations, see [statistical methodology](statistical-methodology.md).

![Completed experiment with task status, outcomes, replay and export controls](screenshots/experiment-results.png)

A completed run with task outcomes and lifecycle, replay and export controls.

![Table comparing original and executed prompts, expected answers and model responses](screenshots/model-responses.png)

Response inspection displays exact prompts and answers. In this historical example, the correct arithmetic working `18 - 9 = 9` was marked ambiguous because it contains multiple numbers.

![Expanded statistical summary showing outcome counts and evaluation coverage](screenshots/statistical-summary-01.png)

A group summary distinguishes evaluation coverage from accuracy, with unavailable estimates shown as null.

![Matched cross-model comparison with two cases and adjusted sign-test results](screenshots/statistical-summary-02.png)

Matched model comparisons on two cases have very limited evidential value. In particular, an interval with identical endpoints is not proof of certainty.

![Export format selector and prepare and download buttons](screenshots/download-export.png)

The dashboard prepares a JSON, CSV or Markdown export for download.
